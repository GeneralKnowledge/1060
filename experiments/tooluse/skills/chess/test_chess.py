"""Chess skill through the runtime (skipped without python-chess or Stockfish).
python3 -m unittest discover -s experiments/tooluse/skills/chess -p 'test_*.py'"""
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
        self.assertIn("Stockfish", r.output["disclosure"])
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


if __name__ == "__main__":
    unittest.main()
