"""Chess skill through the runtime (skipped without python-chess or Stockfish).
python3 -m unittest discover -s experiments/tooluse/skills/chess -p 'test_*.py'"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from runtime import Policy, Registry, Runtime  # noqa: E402
from tool import chess_tools  # noqa: E402

try:
    import chess  # noqa: F401
    import chess_skill
    chess_skill.engine_path()
    HAVE = True
except Exception:   # noqa: BLE001
    HAVE = False


@unittest.skipUnless(HAVE, "needs python-chess and Stockfish")
class Chess(unittest.TestCase):
    def setUp(self):
        os.environ["CHESS_DIR"] = tempfile.mkdtemp()
        self.reg = Registry()
        for t in chess_tools():
            self.reg.register(t)
        self.pol = Policy(())
        self.rt = Runtime(self.reg, self.pol)

    def test_needs_a_grant_then_plays(self):
        self.assertEqual(self.rt.execute("chess_new_game", {"opponent": "Ada"}).status, "denied")
        self.pol.grant("games.play", {"by": "person", "human": True})
        r = self.rt.execute("chess_new_game", {"opponent": "Ada", "bot_colour": "black"})
        self.assertEqual(r.status, "ok")
        gid = r.output["game"]["game_id"]
        r = self.rt.execute("chess_move", {"game_id": gid, "move": "e4"})
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.output["game"]["to_move"], "opponent")
        self.assertIn(r.output["game"]["opening"]["name"], {"King's Pawn Opening", "Open Game", "Sicilian Defence",
                      "French Defence", "Caro-Kann Defence", "Scandinavian Defence", "Pirc Defence", "Alekhine's Defence",
                      "Owen's Defence"})
        bad = self.rt.execute("chess_move", {"game_id": gid, "move": "Ke8"})
        self.assertEqual((bad.status, bad.error["code"]), ("error", "illegal_move"))
        self.assertIn("Legal moves", bad.error["hint"])
        self.assertEqual(self.rt.execute("chess_move", {"game_id": "g1", "move": "e4"}).error["code"], "game_not_found")

    def test_trap_is_noticed(self):
        self.pol.grant("games.play", {"by": "person", "human": True})
        gid = self.rt.execute("chess_new_game", {"opponent": "Ada", "bot_colour": "black", "style": "balanced"}).output["game"]["game_id"]
        # force the bot into the Blackburne Shilling line by editing the game file, then let White grab e5
        import json
        p = Path(os.environ["CHESS_DIR"]) / f"{gid}.json"
        g = json.loads(p.read_text())
        g["uci"] = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "c6d4"]
        g["open_traps"] = ["if Nxe5? then Qg5"]
        p.write_text(json.dumps(g))
        r = self.rt.execute("chess_move", {"game_id": gid, "move": "Nxe5"})
        self.assertEqual(r.output["opponent_move"]["fell_into_trap"], "if Nxe5? then Qg5")
        self.assertIn(r.output["opponent_move"]["quality"], {"mistake", "blunder"})
        self.assertEqual(r.output["game"]["opening"]["name"], "Blackburne Shilling Gambit")
        self.assertIn("Nxe5", r.output["message"])   # the pre-written message names their move


    def test_warnings_come_and_are_followed_up(self):
        self.pol.grant("games.play", {"by": "person", "human": True})
        import chess_skill
        chess_skill.WARN["chance"] = 1.0
        try:
            gid = self.rt.execute("chess_new_game", {"opponent": "Ada", "bot_colour": "black"}).output["game"]["game_id"]
            seen = []
            for mv in ["e4", "Nf3", "Bc4", "d3", "O-O", "c3"]:
                r = self.rt.execute("chess_move", {"game_id": gid, "move": mv})
                if r.status != "ok":
                    break
                w = (r.output.get("bot_move") or {}).get("warning")
                if w:
                    seen.append(w)
                    self.assertIn(w["kind"], {"best", "second", "random", "trap"})
                    self.assertIn(w["move"], r.output["message"])
                    self.assertNotIn("kind", json.dumps(r.output["game"]))   # the kind is never shown to the opponent
            self.assertTrue(seen)
        finally:
            chess_skill.WARN["chance"] = 0.3


class Lines(unittest.TestCase):
    def test_every_line_formats(self):
        import lines
        slots = dict(name="Ada", move="Nf3", their="e4", better="d4", piece="queen", square="d1", attacker="bishop",
                     target="knight", tsq="f6", opening="Italian Game", idea="x.", n=3, pinned="knight", sac="bishop",
                     taken="rook", x="Qh5")
        for k, opts in lines.LINES.items():
            for o in opts:
                o.format(**slots)

    def test_lines_do_not_repeat_until_all_used(self):
        import random
        import lines
        used, rng = {}, random.Random(1)
        n = len(lines.LINES["warn"])
        first = [lines.pick("warn", rng, used, x="Qh5") for _ in range(n)]
        self.assertEqual(len(set(first)), n)                       # a full round: every line once
        nxt = lines.pick("warn", rng, used, x="Qh5")
        self.assertNotEqual(nxt, first[-1])                        # no repeat across the round boundary
        self.assertEqual(lines.pick("move_plain", random.Random(2), {"move_plain": 3}, move="e4") != "", True)  # old format

    def test_warning_messages(self):
        import random
        from lines import compose
        g = {"game_id": "g1", "uci": ["e2e4"] * 6, "opponent": "Ada", "bot_colour": "black"}
        f = {"opponent_move": {"move": "Bc4", "quality": "good", "warning": None},
             "bot_move": {"move": "d6", "style_reasons": [], "warning": {"move": "Qh5", "kind": "random"}}}
        self.assertIn("Qh5", compose(f, g, random.Random(0)))
        f = {"opponent_move": {"move": "Qh5", "quality": "good", "warning": {"move": "Qh5", "kind": "random", "played": True}},
             "bot_move": {"move": "Nf6", "style_reasons": []}}
        m = compose(f, g, random.Random(0))
        self.assertTrue(any(k in m.lower() for k in ("bluff", "wasn't really", "wanted to see")), m)
        f["opponent_move"]["warning"]["kind"] = "trap"                # a sprung bait is told by fell_into_trap
        self.assertNotIn("bluff", compose(f, g, random.Random(0)).lower())

    def test_flair_guard(self):
        from lines import accept_flair
        d = "Bc4, fair enough. d6: my pawns are coming."
        self.assertTrue(accept_flair(d, "Bc4? Cute. d6, and my pawns march on, as always!", ["Bc4", "d6"]))
        self.assertFalse(accept_flair(d, "Bc4, fair. My pawns are coming.", ["Bc4", "d6"]))        # dropped our move
        self.assertFalse(accept_flair(d, "Bc4, fair. d6, then Qh4 next!", ["Bc4", "d6"]))           # invented a move
        self.assertFalse(accept_flair(d, "", ["Bc4", "d6"]))


if __name__ == "__main__":
    unittest.main()
