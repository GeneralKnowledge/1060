"""Chess source: plays real games between ChessBot personalities and broadcasts every move.

ChessBot (GeneralKnowledge/ChessBot) is the chess brain and is not rebuilt here: each move is ChessBot's /move reply
for the personality whose turn it is (best, skill, elo, bad, rebellion, grit), and the engine's own view of every
position is a separate /analyze call (Stockfish MultiPV, no personality). The two are kept apart on screen: the eval
bar and "engine's choice" come from /analyze; the move and its reason tag come from the personality. When they
differ, the move event says so. This runner only keeps the game going (python-chess for the rules) and paces it
(`--move-gap`) so people can follow it; the pause is pacing, not activity, and the studio shows nothing during it.

Bonsai's explanations are a later step: they would arrive as kind "explanation" in their own panel, labelled as
Bonsai's reading, next to the engine's line, never replacing it.
"""
from __future__ import annotations

import itertools
import threading
import json
import os
import time
import uuid

import chess

import events as E
from sources import Source, get_json

PERSONALITIES = {"best": "Stockfish Best", "skill": "Skill 5", "elo": "Elo 1320", "bad": "Bad",
                 "rebellion": "Rebellion", "grit": "Grit"}
DEFAULT_PAIRINGS = [("grit", "rebellion"), ("rebellion", "elo"), ("grit", "skill"), ("bad", "grit"),
                    ("elo", "skill"), ("rebellion", "grit")]


def white_pov(score, white_to_move):
    """ChessBot scores are for the side to move; the eval bar shows White's view."""
    if not score:
        return None
    v = score["value"] if white_to_move else -score["value"]
    return {"unit": score["unit"], "value": v}


def fmt_eval(s):
    if not s:
        return "?"
    if s["unit"] == "mate":
        return f"M{abs(s['value'])}" if s["value"] > 0 else f"-M{abs(s['value'])}"
    return f"{s['value'] / 100:+.2f}"


class ChessSource(Source):
    name = "chess"
    interval = 0.0

    def __init__(self, hub, url="http://127.0.0.1:8000", pairings=None, move_gap=3.0, between_games=20.0,
                 max_plies=240, analyze_ms=250, movetime_ms=None, standings_path=None, games=None):
        super().__init__(hub)
        self.url = url.rstrip("/")
        self.pairings = itertools.cycle(pairings or DEFAULT_PAIRINGS)
        self.move_gap, self.between_games, self.max_plies = move_gap, between_games, max_plies
        self.analyze_ms, self.movetime_ms = analyze_ms, movetime_ms
        self.standings_path = standings_path
        self.standings = json.load(open(standings_path)) if standings_path and os.path.exists(standings_path) else {}
        self.games_left = games
        self.cur_eval = None
        self.in_game = False
        self.allowed = threading.Event()      # the programme director can hold new games (a game in progress ends)
        self.allowed.set()

    def poll(self):
        if self.games_left is not None and self.games_left <= 0:
            self.stop.wait(3600)
            return
        if not self.allowed.is_set():
            self.stop.wait(2)
            return
        get_json(f"{self.url}/health")
        self.error = None
        w, b = next(self.pairings)
        self.in_game = True
        try:
            self.play(w, b)
        finally:
            self.in_game = False
        if self.games_left is not None:
            self.games_left -= 1
        self.stop.wait(self.between_games if self.allowed.is_set() else 1)

    def _analyze(self, fen):
        a = get_json(f"{self.url}/analyze", body={"fen": fen, "multipv": 1, "movetime_ms": self.analyze_ms}, timeout=20)
        ln = a["lines"][0] if a["lines"] else None
        return (ln["san"] if ln else None), (ln["score"] if ln else None)

    def play(self, white, black):
        gid = "g" + uuid.uuid4().hex[:8]
        board = chess.Board()
        names = {chess.WHITE: white, chess.BLACK: black}
        sans, last = [], None
        self.cur_eval = None
        title = f"{PERSONALITIES[white]} vs {PERSONALITIES[black]}"
        self.hub.try_publish(E.make("chess", "game_started", f"New game: {title} (ChessBot personalities)",
                                    f"chess:{gid}#0", "start", self._data(gid, board, names, sans, last, None, None)))
        result, why = None, None
        while not self.stop.is_set():
            if board.is_game_over(claim_draw=True):
                outcome = board.outcome(claim_draw=True)
                result = outcome.result()
                why = outcome.termination.name.replace("_", " ").lower()
                break
            if board.ply() >= self.max_plies:
                result, why = "1/2-1/2", f"move limit ({self.max_plies // 2} moves) set by the runner"
                break
            fen, wtm = board.fen(), board.turn == chess.WHITE
            if not self.cur_eval or self.cur_eval["ply"] != board.ply():
                self._eval_now(gid, board, names, sans, last)
            best_san, ev_w = self.cur_eval["best"], self.cur_eval["white"]
            body = {"fen": fen, "difficulty": names[board.turn], "move_number": board.fullmove_number}
            if self.movetime_ms:
                body["movetime_ms"] = self.movetime_ms
            r = get_json(f"{self.url}/move", body=body, timeout=30)
            mv = chess.Move.from_uci(r["move"])
            if mv not in board.legal_moves:
                result, why = None, f"ChessBot returned an illegal move {r['move']}"
                break
            san = board.san(mv)
            board.push(mv)
            sans.append(san)
            who = PERSONALITIES[names[not board.turn]]
            agree = best_san == san
            last = {"san": san, "uci": r["move"], "by": who, "reason": r.get("reason"), "engine_best": best_san,
                    "agrees": agree, "eval_before": ev_w}
            num = f"{(board.ply() + 1) // 2}{'.' if board.turn == chess.BLACK else '...'}"
            text = f"{who} {num} {san} ({r.get('reason', '?')})" + ("" if agree else f" · engine preferred {best_san}")
            if not board.is_game_over(claim_draw=True):
                self._eval_now(gid, board, names, sans, last, publish=False)   # the eval bar shows the new position
            self.hub.try_publish(E.make("chess", "move", text, f"chess:{gid}#{board.ply()}", "progress",
                                        self._data(gid, board, names, sans, last,
                                                   self.cur_eval["white"] if self.cur_eval["ply"] == board.ply() else None,
                                                   None)))
            self.stop.wait(self.move_gap)
        if result is None and why is None:
            return                                     # stopped
        if result is None:
            self.hub.try_publish(E.make("chess", "status", f"Game abandoned: {why}", f"chess:{gid}#{board.ply()}", "failed"))
            return
        self._record(white, black, result)
        winner = {"1-0": PERSONALITIES[white], "0-1": PERSONALITIES[black]}.get(result)
        text = f"{title}: {result}, " + (f"{winner} wins by {why}" if winner else f"draw ({why})")
        self.hub.try_publish(E.make("chess", "game_over", text, f"chess:{gid}#{board.ply()}", "result",
                                    {**self._data(gid, board, names, sans, last, None, None),
                                     "result": result, "termination": why}))

    def _eval_now(self, gid, board, names, sans, last, publish=True):
        best_san, score = self._analyze(board.fen())
        ev_w = white_pov(score, board.turn == chess.WHITE)
        self.cur_eval = {"ply": board.ply(), "white": ev_w, "text": fmt_eval(ev_w), "best": best_san}
        if publish:
            self.hub.try_publish(E.make("chess", "analysis", f"Engine: {fmt_eval(ev_w)}, best {best_san}",
                                        f"chess:{gid}#{board.ply()}a", "info",
                                        {"quiet": True, **self._data(gid, board, names, sans, last, ev_w, best_san)}))

    def _record(self, white, black, result):
        pts = {"1-0": (1, 0), "0-1": (0, 1), "1/2-1/2": (0.5, 0.5)}[result]
        for p, s in ((white, pts[0]), (black, pts[1])):
            row = self.standings.setdefault(p, {"played": 0, "points": 0.0})
            row["played"] += 1
            row["points"] += s
        if self.standings_path:
            json.dump(self.standings, open(self.standings_path, "w"), indent=1)

    def _data(self, gid, board, names, sans, last, ev_w, best):
        table = sorted(({"name": PERSONALITIES[p], **r} for p, r in self.standings.items()),
                       key=lambda r: (-r["points"], r["played"]))
        panel = {"kind": "chess", "game": gid, "fen": board.fen(), "white": PERSONALITIES[names[chess.WHITE]],
                 "black": PERSONALITIES[names[chess.BLACK]], "to_move": "white" if board.turn else "black",
                 "ply": board.ply(), "moves": sans[-24:], "last": last, "standings": table[:6],
                 "check": board.is_check(), "eval": self.cur_eval}
        title = f"{PERSONALITIES[names[chess.WHITE]]} vs {PERSONALITIES[names[chess.BLACK]]}"
        d = {"panel": panel,
             "headline": {"kicker": "NOW PLAYING", "title": title,
                          "subtitle": f"ChessBot personalities · move {board.fullmove_number} · engine analysis by Stockfish"}}
        if ev_w is not None:
            d["metrics"] = {"eval": {"label": "ENGINE EVAL (WHITE)", "value": fmt_eval(ev_w), "unit": "", "max_age": 60}}
        return d
