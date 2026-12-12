#!/usr/bin/env python3
"""Chess skill: the first tool of the capability library (the entity asked for it with request_capability).

Stockfish finds the good moves behind the scenes; a playing style chooses among the moves that are nearly as good, so the bot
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
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lines  # noqa: E402
import openings  # noqa: E402

STYLES = {
    # defend: bonus for answering the opponent's threat with a named defence; principle: bonus per opening principle
    # followed in the first 12 moves (develop, castle, centre, no early queen trips, don't move a piece twice);
    # not_best: the engine's own top move pays this, so a human-looking alternative wins near-ties; tactic: bonus for a
    # named tactic (fork, pin, discovered attack, double check, sacrifice); book: bonus for staying in a named opening
    # or attack line; hunt: bonus for a line that wins the piece being hunted; whim: random 0..whim per move;
    # pawn: bonus (centipawns) for a pawn move; trap: weight of a trap's value; tolerance: how much worse than the
    # engine's best a stylish move may be; safe: below this evaluation (losing) the style is switched off
    "pawns_and_traps": {"defend": 35, "principle": 15, "whim": 25, "hunt": 45, "tactic": 35, "book": 40, "not_best": 15, "pawn": 45, "trap": 1.0, "tolerance": 90, "safe": -120},
    "trappy": {"defend": 35, "principle": 15, "whim": 25, "hunt": 30, "tactic": 45, "book": 40, "not_best": 15, "pawn": 0, "trap": 1.2, "tolerance": 120, "safe": -120},
    "pawn_storm": {"defend": 30, "principle": 10, "whim": 25, "hunt": 30, "tactic": 25, "book": 30, "not_best": 15, "pawn": 70, "trap": 0.0, "tolerance": 90, "safe": -120},
    "balanced": {"pawn": 0, "trap": 0.0, "tolerance": 0, "safe": -100000},
}
THINK_S = float(os.environ.get("CHESS_THINK_S", "0.25"))   # main search per bot move
PROBE_S = float(os.environ.get("CHESS_PROBE_S", "0.04"))   # each trap probe
MATE = 100000
# The bot plays as itself (user, 2026-12-12): the engine works behind the scenes so chess never runs through the LLM,
# and the style, not the engine's top move, decides what it plays. The skill only plays its own games: no
# operation analyses a position from somewhere else.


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


def voice_path(opponent):
    return games_dir() / ("voice_" + re.sub(r"[^A-Za-z0-9_-]", "_", opponent or "anyone")[:40] + ".json")


def save(g):
    (games_dir() / f"{g['game_id']}.json").write_text(json.dumps(g, indent=1))
    # which lines this opponent has already heard, so the next game does not start with the same ones
    voice_path(g.get("opponent")).write_text(json.dumps(g.get("said", {})))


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


NAMES = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
VALUE = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def pv_captures(b, pv, me, plies=7):
    """Opponent pieces the bot captures along a line: [(ply, square the piece stands on NOW, piece_type)].
    Pieces are followed through the line, so a piece that moves before it is taken is named by where it is now."""
    import chess
    bb, out = b.copy(), []
    now = {sq: sq for sq, p in bb.piece_map().items() if p.color != me}   # current square -> square at the start
    for i, x in enumerate(pv[:plies]):
        if bb.turn == me and bb.is_capture(x):
            sq = x.to_square
            if bb.is_en_passant(x):
                sq = x.to_square + (-8 if me == chess.WHITE else 8)
            if sq in now:
                out.append((i, now.pop(sq), bb.piece_type_at(sq) or chess.PAWN))
        elif bb.turn != me and x.from_square in now:
            now[x.to_square] = now.pop(x.from_square)
        bb.push(x)
    return out


def plan_facts(g, status):
    """What the model can taunt with: the piece being hunted and how the hunt goes."""
    import chess
    p = g.get("plan") or g.get("last_plan")
    if not p:
        return None
    ideas = {"new": f"Announce you're coming for their {NAMES[p['piece']]}.",
             "hunting": f"Remind them their {NAMES[p['piece']]} still isn't safe.",
             "captured": f"Gloat: you took the {NAMES[p['piece']]} you promised.",
             "escaped": f"Their {NAMES[p['piece']]} ran; say you're still after it.",
             "gave_up": f"Admit the {NAMES[p['piece']]} got away, for now."}
    return {"target": NAMES[p["piece"]], "square": chess.square_name(p["square"]), "status": status,
            "moves_hunting": len(g["uci"]) // 2 - p["since"] // 2, "taunt_idea": ideas[status],
            "pieces_taken_so_far": len(g.get("taken", []))}


def tactics(b, m, me):
    """Named tactics a move makes (what a human would call it). b: position before the move."""
    import chess
    out = []
    moved = b.piece_type_at(m.from_square)
    before_att = {sq: b.attackers(me, sq) for sq, p in b.piece_map().items() if p.color != me}
    pinned_before = {sq for sq, p in b.piece_map().items() if p.color != me and b.is_pinned(not me, sq)}
    bb = b.copy()
    bb.push(m)
    if bb.is_checkmate():
        return ["checkmate"]
    if len(bb.checkers()) >= 2:
        out.append("double check")
    hit = [sq for sq in bb.attacks(m.to_square) if (p := bb.piece_at(sq)) and p.color != me
           and (VALUE[p.piece_type] >= 3 or p.piece_type == chess.KING)]
    if len(hit) >= 2 and moved != chess.KING:
        out.append(f"fork: {NAMES[moved]} hits " + " and ".join(NAMES[bb.piece_type_at(q)] for q in hit[:3]))
    for sq, p in bb.piece_map().items():
        if p.color != me and sq not in pinned_before and bb.is_pinned(not me, sq) and VALUE[p.piece_type] >= 3:
            out.append(f"pin on the {NAMES[p.piece_type]}")
            break
    for sq, p in bb.piece_map().items():   # a piece that did not move now attacks something big
        if p.color != me and VALUE[p.piece_type] >= 5:
            new = {a for a in bb.attackers(me, sq) if a != m.to_square} - set(before_att.get(sq, ()))
            if new:
                out.append(f"discovered attack on the {NAMES[p.piece_type]}")
                break
    if not b.is_capture(m) and moved != chess.PAWN and bb.is_attacked_by(not me, m.to_square) \
            and not bb.is_attacked_by(me, m.to_square) and VALUE[moved] >= 3:
        out.append(f"{NAMES[moved]} sacrifice")
    return out


def threat(eng, b, me):
    """What the opponent threatens if we did nothing (null move), as a human would ask 'what is he up to?'.
    -> {by_sq, target_sq, piece, kind} or None"""
    import chess
    import chess.engine
    if b.is_check():
        c = list(b.checkers())
        return {"kind": "check", "by_sq": c[0], "target_sq": b.king(me), "piece": chess.KING} if c else None
    nb = b.copy()
    nb.push(chess.Move.null())
    try:
        info = eng.analyse(nb, chess.engine.Limit(time=PROBE_S * 2))
    except Exception:   # noqa: BLE001 - null-move positions the engine refuses
        return None
    pv = info.get("pv") or []
    if not pv:
        return None
    t = pv[0]
    sc = info["score"].pov(not me)
    if sc.is_mate() and sc.mate() > 0:
        return {"kind": "mate", "by_sq": t.from_square, "target_sq": nb.king(me), "piece": chess.KING}
    if nb.is_capture(t) and (pt := nb.piece_type_at(t.to_square)) and VALUE[pt] >= 3 and \
            (not nb.is_attacked_by(me, t.to_square) or VALUE[nb.piece_type_at(t.from_square)] < VALUE[pt]):
        return {"kind": "attack", "by_sq": t.from_square, "target_sq": t.to_square, "piece": pt}
    return None


def defence(b, m, me, th):
    """The named defence a move uses against a threat (None if it ignores it)."""
    import chess
    if not th:
        return None
    bb = b.copy()
    bb.push(m)
    tname = NAMES[th["piece"]]
    attacker = NAMES.get(b.piece_type_at(th["by_sq"]), "piece")
    if th["kind"] == "check":
        if m.to_square == th["by_sq"]:
            return f"takes the checking {attacker}"
        if b.piece_type_at(m.from_square) == chess.KING:
            return "steps out of check"
        return "blocks the check"
    if m.to_square == th["by_sq"]:
        return f"takes the attacking {attacker}"
    if b.is_castling(m):
        return "castles to safety"
    if m.from_square == th["target_sq"]:
        return f"moves the {tname} out of danger"
    if th["kind"] == "attack" and bb.piece_at(th["target_sq"]) and bb.is_attacked_by(me, th["target_sq"]) \
            and len(bb.attackers(me, th["target_sq"])) > len(b.attackers(me, th["target_sq"])):
        return f"defends the {tname}"
    if th["by_sq"] in chess.SquareSet(chess.between(th["by_sq"], th["target_sq"])) or \
            m.to_square in chess.SquareSet(chess.between(th["by_sq"], th["target_sq"])):
        return "blocks the attack"
    if bb.is_check() or any((p := bb.piece_at(q)) and p.color != me and VALUE[p.piece_type] >= 5 for q in bb.attacks(m.to_square)):
        return "counter-attacks"
    return None


def principles(b, m, me, sans, uci):
    """Opening principles a move follows (first 12 moves only)."""
    import chess
    if len(sans) >= 24:
        return []
    out, pt = [], b.piece_type_at(m.from_square)
    back = 0 if me == chess.WHITE else 7
    if pt in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(m.from_square) == back:
        out.append("develops a piece")
    if b.is_castling(m):
        out.append("castles")
    if m.to_square in (chess.D4, chess.E4, chess.D5, chess.E5) and pt in (chess.PAWN, chess.KNIGHT):
        out.append("takes the centre")
    if pt == chess.QUEEN and len(sans) < 12 and not b.is_capture(m):
        out.append("-early queen")
    mine = [u for i, u in enumerate(uci) if (i % 2 == 0) == (me == chess.WHITE)]
    if pt not in (chess.PAWN, chess.KING) and not b.is_capture(m) and len(sans) < 16 and \
            any(chess.Move.from_uci(x).to_square == m.from_square for x in mine):
        out.append("-moves a piece twice")
    return out


def book_line(sans_after):
    """A named opening or attack line the game is still following after this move."""
    best = None
    for n, line, _ in openings.OPENINGS:
        ms = line.split()
        if len(ms) >= len(sans_after) and ms[:len(sans_after)] == sans_after and (best is None or len(ms) < len(best[1])):
            best = (n, ms)
    return best[0] if best else None


def bot_move(g, b):
    """Engine analysis, then the style's choice among near-best moves. -> facts about the move"""
    import chess
    import chess.engine
    me = b.turn
    st = STYLES[g["style"]]
    whim = random.Random(f"{g['game_id']}:{len(g['uci'])}")
    sans, bb0 = [], chess.Board()
    for u in g["uci"]:
        mv0 = chess.Move.from_uci(u)
        sans.append(bb0.san(mv0))
        bb0.push(mv0)
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as eng:
        infos = eng.analyse(b, chess.engine.Limit(time=THINK_S), multipv=8)
        cands = [(i["pv"][0], cp(i["score"], me), i["pv"]) for i in infos if i.get("pv")]
        best_move, best, best_pv = cands[0]
        styled = st["tolerance"] > 0 and best > st["safe"]
        scored = []
        plan, hunt_seen = g.get("plan"), False
        th = threat(eng, b, me) if styled else None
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
            if styled and plan and any(sq == plan["square"] for _, sq, _ in pv_captures(b, pv, me)):
                bonus += st.get("hunt", 0)
                reasons.append(f"goes after the {NAMES[plan['piece']]}")
                hunt_seen = True
            if styled and st.get("tactic"):
                tk = tactics(b, m, me)
                if tk:
                    bonus += st["tactic"]
                    reasons += tk
            if styled and st.get("book") and len(sans) < 16:
                bl = book_line(sans + [b.san(m)])
                if bl:
                    bonus += st["book"]
                    reasons.append(f"book: {bl}")
            if styled and th and st.get("defend"):
                dn = defence(b, m, me, th)
                if dn:
                    bonus += st["defend"]
                    reasons.append(dn)
            if styled and st.get("principle"):
                for pr in principles(b, m, me, sans, g["uci"]):
                    bonus += -st["principle"] if pr.startswith("-") else st["principle"]
                    if not pr.startswith("-"):
                        reasons.append(pr)
            if styled and m == best_move:
                bonus -= st.get("not_best", 0)
            if styled:
                bonus += whim.uniform(0, st.get("whim", 0))   # character, not a fixed table: varies per game
            scored.append((s + bonus - (0 if m == best_move else 0.1), m, s, pv, reasons, traps))
        scored.sort(key=lambda x: -x[0])
        _, m, s, pv, reasons, traps = scored[0]
    # the hunt: a human-like intention that spans moves (user, 2026-12-12)
    plan_status = None
    if b.is_capture(m):
        g.setdefault("taken", []).append(NAMES[b.piece_type_at(m.to_square) or 1])
    if plan and b.is_capture(m) and m.to_square == plan["square"]:
        g["last_plan"], g["plan"], plan_status = plan, None, "captured"
    elif plan:
        plan["misses"] = 0 if hunt_seen else plan["misses"] + 1
        plan_status = "hunting"
        if plan["misses"] >= 3:
            g["last_plan"], g["plan"], plan_status = plan, None, "gave_up"
    if not g.get("plan") and plan_status != "captured" and styled:
        # a piece the bot wins later in its intended line (not the one it takes right now)
        targets = [(VALUE[pt], -i, sq, pt) for i, sq, pt in pv_captures(b, pv, me, plies=9) if i >= 2 and VALUE[pt] >= 3]
        if targets:
            v, _, sq, pt = max(targets)
            g["plan"] = {"square": sq, "piece": pt, "since": len(g["uci"]), "misses": 0}
            plan_status = "new" if plan_status != "gave_up" else plan_status
    taken = NAMES[b.piece_type_at(m.to_square) or 1] if b.is_capture(m) else None
    warning = pick_warning(g, b, m, traps, styled, whim)
    san = b.san(m)
    line = []
    bb = b.copy()
    for x in pv[:4]:
        line.append(bb.san(x))
        bb.push(x)
    return {"move": san, "uci": m.uci(), "eval_cp": s, "engine_best": b.san(best_move), "engine_best_eval_cp": best,
            "cost_of_style_cp": best - s, "style_reasons": reasons or (["engine's choice"] if m == best_move else []),
            "engine_top_move": m == best_move,
            "traps_set": traps, "expected_line": " ".join(line), "style_active": styled, "warning": warning,
            "plan": plan_facts(g, plan_status) if plan_status else None, "taken": taken,
            "threat_parts": {"kind": th["kind"], "attacker": NAMES.get(b.piece_type_at(th["by_sq"]), "piece"),
                             "target": NAMES[th["piece"]], "tsq": chess.square_name(th["target_sq"])} if th else None,
            "threat_faced": (f"their {NAMES.get(b.piece_type_at(th['by_sq']), 'piece')} on {chess.square_name(th['by_sq'])} "
                             + ("was giving check" if th["kind"] == "check" else "threatened mate" if th["kind"] == "mate"
                                else f"was after the {NAMES[th['piece']]} on {chess.square_name(th['target_sq'])}"))
            if th else None}


WARN = {"chance": 0.3, "kinds": {"best": 0.4, "second": 0.3, "random": 0.3}}


def pick_warning(g, b, m, traps, styled, rng):
    """Now and then the bot tells the opponent not to play a move, as a person would (user, 2026-12-12). The move
    is their best reply (reverse psychology), their second best, or any legal move (a bluff); after a trap it is
    the bait. The opponent cannot tell which. -> {"move", "kind"} or None; the kind stays in the game file."""
    import chess
    import chess.engine
    if not styled or len(g["uci"]) < 4 or rng.random() > WARN["chance"]:
        g["warning"] = None
        return None
    b2 = b.copy()
    b2.push(m)
    if b2.is_game_over():
        g["warning"] = None
        return None
    bait = next((t[3:t.index("?")] for t in traps if t.startswith("if ") and "?" in t), None)
    if bait:
        kind, mv = "trap", bait
    else:
        kind = rng.choices(list(WARN["kinds"]), weights=list(WARN["kinds"].values()))[0]
        if kind == "random":
            mv = b2.san(rng.choice(list(b2.legal_moves)))
        else:
            with chess.engine.SimpleEngine.popen_uci(engine_path()) as eng:
                infos = eng.analyse(b2, chess.engine.Limit(time=PROBE_S * 3), multipv=2)
            pvs = [i["pv"][0] for i in infos if i.get("pv")]
            if kind == "second" and len(pvs) < 2:
                kind = "best"
            mv = b2.san(pvs[0 if kind == "best" else 1])
    g["warning"] = {"move": mv, "kind": kind}
    return {"move": mv, "kind": kind}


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
    san = b_before.san(move)
    loss = 0 if best_san == san else max(0, best - after)   # their move was the engine's: search noise is not a mistake
    sprung = [t for t in g.get("open_traps", []) if t.startswith(f"if {san}?")]
    w = g.get("warning")
    return {"move": san, "quality": judge(loss), "loss_cp": loss, "better_was": best_san if loss > 50 else None,
            "fell_into_trap": sprung[0] if sprung else None,
            "warning": ({"move": w["move"], "kind": w["kind"], "played": san.rstrip("+#") == w["move"].rstrip("+#")}
                        if w else None)}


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
    vp = voice_path(a["opponent"])
    if vp.exists():
        g["said"] = json.loads(vp.read_text())
    b = board_of(g)
    out = {}
    if colour == "white":
        bm = bot_move(g, b)
        g["uci"].append(bm["uci"])
        g["open_traps"] = bm["traps_set"]
        out["bot_move"] = bm
        b = board_of(g)
    res = {**out, "game": summary(g, b)}
    res["message"] = lines.compose({"kind": "new_game", "bot_move": out.get("bot_move")}, g)
    save(g)
    return res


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
    g["warning"] = None
    p = g.get("plan")
    if p and mv.from_square == p["square"]:   # the hunted piece moved: follow it
        p["square"] = mv.to_square
        review["moved_hunted_piece"] = NAMES[p["piece"]]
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
    res = {**out, "game": summary(g, b), "result": g["result"]}
    res["message"] = lines.compose({**out, "opening": res["game"]["opening"], "result": g["result"]}, g)
    save(g)
    return res


def op_state(a):
    need_chess()
    g = load(a["game_id"])
    return {"game": summary(g, board_of(g)), "result": g.get("result")}


def op_resign(a):
    need_chess()
    g = load(a["game_id"])
    g["result"] = g.get("result") or "opponent resigned"
    msg = lines.compose({"result": g["result"]}, g)
    save(g)
    return {"game": summary(g, board_of(g)), "result": g["result"], "message": msg}


OPS = {"new_game": op_new_game, "move": op_move, "state": op_state, "resign": op_resign}

if __name__ == "__main__":
    try:
        args = json.load(sys.stdin)
        print(json.dumps(OPS[sys.argv[1]](args)))
    except SkillError as e:
        print(json.dumps({"tool_error": {"code": e.code, "message": e.message, "hint": e.hint}}))
