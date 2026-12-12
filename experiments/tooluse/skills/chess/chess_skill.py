#!/usr/bin/env python3
"""Chess skill: the first tool of the capability library (the entity asked for it with request_capability).

Stockfish finds the good moves (openly: every new game says so in "disclosure"); a playing style chooses among the moves that are nearly as good, so the bot
has a character without throwing games away; the skill returns facts (opening, threats, traps set or sprung,
how good the opponent's move was) and the model turns them into commentary. The model never has to calculate
chess, it only has to talk about it.

Run as a script tool: python3 chess_skill.py <op>, one JSON object of arguments on stdin, JSON on stdout.
  new_game  {opponent, bot_colour: white|black|random, style, channel?}
  move      {game_id, move}            the opponent's move (SAN like Nf3 or UCI like g1f3); the bot replies
  state     {game_id}
  resign    {game_id}                   the opponent resigns
Styles: pawns_and_traps (the user's example: push pawns, set traps, still play to win), trappy, pawn_storm,
balanced (plain engine). Games are JSON files in $CHESS_DIR (default: ./games next to this file).
Needs python-chess (pip install chess) and Stockfish ($STOCKFISH, or stockfish on PATH, or /usr/games/stockfish)."""
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openings  # noqa: E402

STYLES = {
    # pawn: bonus (centipawns) for a pawn move; trap: weight of a trap's value; tolerance: how much worse than the
    # engine's best a stylish move may be; safe: below this evaluation (losing) the style is switched off
    "pawns_and_traps": {"pawn": 45, "trap": 1.0, "tolerance": 90, "safe": -120},
    "trappy": {"pawn": 0, "trap": 1.2, "tolerance": 120, "safe": -120},
    "pawn_storm": {"pawn": 70, "trap": 0.0, "tolerance": 90, "safe": -120},
    "balanced": {"pawn": 0, "trap": 0.0, "tolerance": 0, "safe": -100000},
}
THINK_S = float(os.environ.get("CHESS_THINK_S", "0.25"))   # main search per bot move
PROBE_S = float(os.environ.get("CHESS_PROBE_S", "0.04"))   # each trap probe
MATE = 100000
# Open about the engine (user, 2026-12-12): the engine is how the bot plays without running chess through the LLM,
# not something to hide or to help anyone cheat with. The skill only plays its own games: there is no operation
# that analyses a position from somewhere else.
DISCLOSURE = ("Bonsai plays its moves with the Stockfish chess engine, steered by its playing style; Bonsai explains "
              "the moves. It only analyses games it is playing itself.")


class SkillError(Exception):
    def __init__(self, code, message, hint=""):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


def need_chess():
    try:
        import chess  # noqa: F401
        import chess.engine  # noqa: F401
    except ImportError:
        raise SkillError("missing_dependency", "python-chess is not installed", "pip install chess")


def engine_path():
    p = os.environ.get("STOCKFISH") or shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
    if not p:
        raise SkillError("missing_dependency", "Stockfish is not installed", "sudo apt install stockfish (or set STOCKFISH)")
    return p


def games_dir():
    d = Path(os.environ.get("CHESS_DIR") or Path(__file__).resolve().parent / "games")
    d.mkdir(parents=True, exist_ok=True)
    return d


def load(gid):
    p = games_dir() / f"{gid}.json"
    if not gid.replace("_", "").isalnum() or not p.exists():
        raise SkillError("game_not_found", f"no game {gid!r}", "chess_new_game starts one; chess_state needs its game_id.")
    return json.loads(p.read_text())


def save(g):
    (games_dir() / f"{g['game_id']}.json").write_text(json.dumps(g, indent=1))


def cp(score, colour):
    return score.pov(colour).score(mate_score=MATE)


def board_of(g):
    import chess
    b = chess.Board()
    for u in g["uci"]:
        b.push_uci(u)
    return b


def material(b):
    import chess
    v = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return {c: sum(v.get(p.piece_type, 0) for p in b.piece_map().values() if p.color == c) for c in (chess.WHITE, chess.BLACK)}


def natural_replies(b, limit=6):
    """Replies a human is tempted by: captures (biggest first) and checks."""
    import chess
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, None: 0}
    out = []
    for m in b.legal_moves:
        cap = b.piece_type_at(m.to_square) if b.is_capture(m) else None
        if b.is_en_passant(m):
            cap = chess.PAWN
        chk = b.gives_check(m)
        if cap:
            out.append((-(vals[cap] * 2 + (1 if chk else 0)), m, 1.0))
        elif chk:   # a check that wins nothing is less tempting
            out.append((-1, m, 0.5))
    out.sort(key=lambda x: x[0])
    return [(m, w) for _, m, w in out[:limit]]


def traps_after(eng, b, me):
    """b: position after our candidate move (opponent to move). A trap = a natural reply that is not the
    opponent's best and after which we gain at least 1.5 pawns. -> (value, [descriptions])"""
    import chess.engine
    base = cp(eng.analyse(b, chess.engine.Limit(time=PROBE_S))["score"], me)
    found = []
    for r, w in natural_replies(b):
        san = b.san(r)
        b.push(r)
        try:
            info = eng.analyse(b, chess.engine.Limit(time=PROBE_S))
            gain = cp(info["score"], me) - base
            if gain >= 200:
                pv = info.get("pv") or []
                punish = b.san(pv[0]) if pv else "?"
                found.append((min(gain, 900) * w, f"if {san}? then {punish}"))
        finally:
            b.pop()
    found.sort(reverse=True)
    return (found[0][0] if found else 0.0), [d for _, d in found[:2]]


def judge(loss):
    return ("best" if loss <= 10 else "good" if loss <= 50 else "inaccuracy" if loss <= 100
            else "mistake" if loss <= 250 else "blunder")


def bot_move(g, b):
    """Engine analysis, then the style's choice among near-best moves. -> facts about the move"""
    import chess
    import chess.engine
    me = b.turn
    st = STYLES[g["style"]]
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as eng:
        infos = eng.analyse(b, chess.engine.Limit(time=THINK_S), multipv=6)
        cands = [(i["pv"][0], cp(i["score"], me), i["pv"]) for i in infos if i.get("pv")]
        best_move, best, best_pv = cands[0]
        styled = st["tolerance"] > 0 and best > st["safe"]
        scored = []
        for m, s, pv in cands:
            loss = best - s
            if loss > st["tolerance"] and m != best_move:
                continue
            reasons, bonus, traps = [], 0.0, []
            if styled and b.piece_type_at(m.from_square) == chess.PAWN and st["pawn"]:
                bonus += st["pawn"]
                reasons.append("pawn move (style)")
            if styled and st["trap"]:
                b.push(m)
                tv, traps = traps_after(eng, b, me)
                b.pop()
                if tv:
                    bonus += st["trap"] * tv / 6
                    reasons.append("sets a trap")
            scored.append((s + bonus - (0 if m == best_move else 0.1), m, s, pv, reasons, traps))
        scored.sort(key=lambda x: -x[0])
        _, m, s, pv, reasons, traps = scored[0]
    san = b.san(m)
    line = []
    bb = b.copy()
    for x in pv[:4]:
        line.append(bb.san(x))
        bb.push(x)
    return {"move": san, "uci": m.uci(), "eval_cp": s, "engine_best": b.san(best_move), "engine_best_eval_cp": best,
            "cost_of_style_cp": best - s, "style_reasons": reasons or (["engine's choice"] if m == best_move else []),
            "traps_set": traps, "expected_line": " ".join(line), "style_active": styled}


def opponent_review(g, b_before, move):
    """How good was the opponent's move, and did it fall into a trap we set?"""
    import chess
    import chess.engine
    me = b_before.turn
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as eng:
        info = eng.analyse(b_before, chess.engine.Limit(time=THINK_S))
        best = cp(info["score"], me)
        best_san = b_before.san(info["pv"][0]) if info.get("pv") else None
        b = b_before.copy()
        b.push(move)
        after = cp(eng.analyse(b, chess.engine.Limit(time=THINK_S))["score"], me)
    loss = max(0, best - after)
    san = b_before.san(move)
    sprung = [t for t in g.get("open_traps", []) if t.startswith(f"if {san}?")]
    return {"move": san, "quality": judge(loss), "loss_cp": loss, "better_was": best_san if loss > 50 else None,
            "fell_into_trap": sprung[0] if sprung else None}


def status(b):
    import chess
    if b.is_checkmate():
        return "checkmate"
    if b.is_stalemate():
        return "stalemate"
    if b.is_insufficient_material() or b.can_claim_draw():
        return "draw"
    return "check" if b.is_check() else "playing"


def summary(g, b):
    import chess
    sans, bb = [], chess.Board()
    for u in g["uci"]:
        mv = chess.Move.from_uci(u)
        sans.append(bb.san(mv))
        bb.push(mv)
    mat = material(b)
    bot = chess.WHITE if g["bot_colour"] == "white" else chess.BLACK
    return {"game_id": g["game_id"], "opponent": g["opponent"], "bot_colour": g["bot_colour"], "style": g["style"],
            "moves": " ".join(f"{i // 2 + 1}.{s}" if i % 2 == 0 else s for i, s in enumerate(sans)),
            "to_move": "bot" if b.turn == bot else "opponent", "status": status(b), "fen": b.fen(),
            "board": str(b), "material_bot_minus_opponent": mat[bot] - mat[not bot],
            "opening": openings.name(sans), "channel": g.get("channel")}


# ------------------------------------------------------------------ ops
def op_new_game(a):
    need_chess()
    engine_path()
    colour = a.get("bot_colour", "random")
    if colour == "random":
        colour = random.choice(["white", "black"])
    style = a.get("style", "pawns_and_traps")
    if style not in STYLES:
        raise SkillError("bad_style", f"unknown style {style!r}", f"one of {sorted(STYLES)}")
    g = {"game_id": f"g{int(time.time() * 1000) % 10 ** 9}", "opponent": a["opponent"], "bot_colour": colour,
         "style": style, "channel": a.get("channel"), "uci": [], "open_traps": [], "result": None}
    b = board_of(g)
    out = {}
    if colour == "white":
        bm = bot_move(g, b)
        g["uci"].append(bm["uci"])
        g["open_traps"] = bm["traps_set"]
        out["bot_move"] = bm
        b = board_of(g)
    save(g)
    return {**out, "game": summary(g, b), "disclosure": DISCLOSURE}


def op_move(a):
    need_chess()
    import chess
    g = load(a["game_id"])
    if g.get("result"):
        raise SkillError("game_over", f"the game is over ({g['result']})", "chess_new_game starts a new one.")
    b = board_of(g)
    bot = chess.WHITE if g["bot_colour"] == "white" else chess.BLACK
    if b.turn == bot:
        raise SkillError("not_your_turn", "it is the bot's turn", "This should not happen; chess_state shows the game.")
    mv = None
    for parse in (b.parse_san, b.parse_uci):
        try:
            mv = parse(a["move"].strip())
            break
        except ValueError:
            continue
    if mv is None:
        legal = sorted(b.san(m) for m in b.legal_moves)
        raise SkillError("illegal_move", f"{a['move']!r} is not a legal move here",
                         f"Legal moves: {', '.join(legal[:40])}")
    review = opponent_review(g, b, mv)
    g["uci"].append(mv.uci())
    b.push(mv)
    out = {"opponent_move": review}
    if status(b) == "playing" or status(b) == "check":
        bm = bot_move(g, b)
        g["uci"].append(bm["uci"])
        g["open_traps"] = bm["traps_set"]
        b.push(chess.Move.from_uci(bm["uci"]))
        out["bot_move"] = bm
    st = status(b)
    if st in ("checkmate", "stalemate", "draw"):
        g["result"] = ("bot wins" if b.turn != bot else "opponent wins") if st == "checkmate" else st
    save(g)
    return {**out, "game": summary(g, b), "result": g["result"]}


def op_state(a):
    need_chess()
    g = load(a["game_id"])
    return {"game": summary(g, board_of(g)), "result": g.get("result")}


def op_resign(a):
    need_chess()
    g = load(a["game_id"])
    g["result"] = g.get("result") or "opponent resigned"
    save(g)
    return {"game": summary(g, board_of(g)), "result": g["result"]}


OPS = {"new_game": op_new_game, "move": op_move, "state": op_state, "resign": op_resign}

if __name__ == "__main__":
    try:
        args = json.load(sys.stdin)
        print(json.dumps(OPS[sys.argv[1]](args)))
    except SkillError as e:
        print(json.dumps({"tool_error": {"code": e.code, "message": e.message, "hint": e.hint}}))
