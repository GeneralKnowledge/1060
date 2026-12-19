"""Loss attribution: where and why does a compressed net lose games against the original?

For every game the candidate lost (and every draw it had a clear advantage in), a judge
engine (default: the big net at 50k nodes, stronger than either player) scores each
position. From the judge's eval curve, seen from the candidate's side, we find:

- turn: the first candidate move that lost >= 50 cp and after which the position never
  came back to within 50 cp of where the game started (the disadvantage appears);
- decisive: the first ply after which the candidate stays at <= -300 cp (the game is lost);
- the phase (piece count, as e1/positions.py) at each.

At the turn move we attach flags (several can hold):
- search: the original net, same nodes, fresh hash, plays the same move -> the mistake
  is not caused by the compression (search horizon / shared blind spot);
- ranking: the original plays a different move -> the compressed eval ranked moves wrongly;
- eval_error: candidate and original static evals differ by >= 50 cp before or after the move;
- missed_tactic: the judge's best move was forcing (capture, check, promotion) and the
  played move lost >= 100 cp;
- defence: the candidate was already worse (<= -50) when it made the move;
- conversion: the candidate had been >= +150 earlier in the game (it was winning).
and one primary label, in this priority: search, conversion, defence, missed_tactic,
ranking (eval_error is reported beside it as the likely cause of a ranking error).

python3 e1/pgnloss.py --pgn games.pgn --cand C --cand-nnue net.nnue --orig ORIG.nnue \
    --big BIG.nnue --sf SF --out loss.json [--max-games N] [--workers 2]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.pgn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e1.decisions import Engine  # noqa: E402
from e1.evalerr import blend, raw_evals  # noqa: E402
from e1.positions import phase  # noqa: E402

CLIP = 1000
SCORE = re.compile(r"^([+-]?)(M?)(\d+(?:\.\d+)?)/")


def clip(v):
    return max(-CLIP, min(CLIP, v))


def own_scores(game, side):
    """Scores the opponent printed (its own POV) -> candidate POV, by ply; used as a cheap
    pre-filter for draws."""
    out = []
    node = game
    ply = 0
    while node.variations:
        node = node.variation(0)
        mover = chess.WHITE if ply % 2 == 0 else chess.BLACK
        if game.board().turn == chess.BLACK:
            mover = not mover
        c = getattr(node, "comment", None)
        c = c if isinstance(c, str) else " ".join(getattr(node, "comments", []) or [])
        m = SCORE.match(c.strip())
        if m and mover != side:
            v = 10000 if m[2] else float(m[3]) * 100
            v = -v if m[1] == "-" else v
            out.append(-v)
        ply += 1
    return out


def analyse_game(job):
    pgn, cand, a = job
    g = chess.pgn.read_game(io.StringIO(pgn))
    side = chess.WHITE if g.headers["White"] == cand else chess.BLACK
    res = g.headers["Result"]
    won = (res == "1-0") == (side == chess.WHITE) and res != "1/2-1/2"
    if won:
        return None
    draw = res == "1/2-1/2"
    if draw and max(own_scores(g, side) or [0]) < a.conv_cp:
        return None
    board = g.board()
    fens, moves, movers = [board.fen()], [], []
    for mv in g.mainline_moves():
        moves.append(mv)
        movers.append(board.turn)
        board.push(mv)
        fens.append(board.fen())
    judge = Engine(a.sf, "big", a.big)
    S, jbest = [], []
    for k, fen in enumerate(fens):
        b = chess.Board(fen)
        if b.is_checkmate():
            v, bm = -100000, None
        elif b.is_game_over(claim_draw=False):
            v, bm = 0, None
        else:
            bm, lines = judge.go(fen, a.judge_nodes)
            v = lines.get(1, (0, bm))[0]
        pov = v if b.turn == side else -v
        S.append(clip(pov))
        jbest.append(bm)
    judge.close()
    n = len(fens)
    start = S[0]
    cmoves = [k for k in range(len(moves)) if movers[k] == side]
    delta = {k: S[k] - S[k + 1] for k in cmoves}
    turn = None
    for k in cmoves:
        if delta[k] >= 50 and all(s <= start - 50 for s in S[k + 1:]) and S[k + 1] <= start - 100:
            turn = k
            break
    if draw:
        peak = max(range(n), key=lambda i: S[i])
        after = [k for k in cmoves if k >= peak]
        turn = max(after, key=lambda k: delta[k]) if after else None
    if turn is None and cmoves:
        turn = max(cmoves, key=lambda k: delta[k])
    decisive = None
    if not draw:
        for k in range(n):
            if all(s <= -300 for s in S[k:]):
                decisive = k
                break
    rec = {"result": "draw" if draw else "loss", "side": "white" if side else "black",
           "start": start, "plies": len(moves), "curve": S}
    if turn is None:
        rec["turn"] = None
        return rec
    tb = chess.Board(fens[turn])
    played = moves[turn]
    orig = Engine(a.sf, "small", a.orig)
    obest, _ = orig.go(fens[turn], a.play_nodes)
    orig.close()
    jb = chess.Move.from_uci(jbest[turn]) if jbest[turn] else None
    forcing = bool(jb) and (tb.is_capture(jb) or tb.gives_check(jb) or jb.promotion is not None)
    flags = {
        "search": obest == played.uci(),
        "ranking": obest != played.uci(),
        "missed_tactic": forcing and jb != played and delta[turn] >= 100,
        "defence": S[turn] <= -50,
        "conversion": max(S[:turn + 1]) >= a.conv_cp,
    }
    rec.update({"turn": turn, "turn_move": tb.fullmove_number, "turn_phase": phase(tb), "turn_loss": delta[turn],
                "turn_before": S[turn], "played": played.uci(), "orig_move": obest, "judge_move": jbest[turn],
                "fen": fens[turn], "flags": flags,
                "decisive": decisive,
                "decisive_phase": phase(chess.Board(fens[decisive])) if decisive is not None else None})
    return rec


def primary(r):
    f = r["flags"]
    for k in ("search", "conversion", "defence", "missed_tactic", "ranking"):
        if f.get(k):
            return k
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True, nargs="+")
    ap.add_argument("--cand", default="C")
    ap.add_argument("--cand-nnue", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--big", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--judge-nodes", type=int, default=50000)
    ap.add_argument("--play-nodes", type=int, default=20000)
    ap.add_argument("--conv-cp", type=int, default=150)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    games = []
    for path in a.pgn:
        with open(path) as f:
            while (g := chess.pgn.read_game(f)) is not None:
                games.append(str(g))
    if a.max_games:
        games = games[:a.max_games]
    jobs = [(p, a.cand, a) for p in games]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = [r for r in ex.map(analyse_game, jobs) if r is not None]
    # static evals at the turn positions (before and after the move): candidate vs original
    turned = [r for r in recs if r.get("turn") is not None]
    if turned:
        fens = []
        for r in turned:
            b = chess.Board(r["fen"])
            fens.append(r["fen"])
            b.push(chess.Move.from_uci(r["played"]))
            fens.append(b.fen())
        ref = blend(raw_evals(a.sf, fens, a.big, a.orig), "small")
        cand = blend(raw_evals(a.sf, fens, a.big, a.cand_nnue), "small")
        for i, r in enumerate(turned):
            err = max(abs(cand[2 * i] - ref[2 * i]), abs(cand[2 * i + 1] - ref[2 * i + 1]))
            r["static_err"] = float(err)
            r["flags"]["eval_error"] = bool(err >= 50)
            r["primary"] = primary(r)
    summ = summarise(recs)
    json.dump({"args": {k: v for k, v in vars(a).items()}, "summary": summ, "games": recs}, open(a.out, "w"))
    print(json.dumps(summ, indent=1))


def summarise(recs):
    turned = [r for r in recs if r.get("turn") is not None]
    out = {"games": len(recs), "losses": sum(r["result"] == "loss" for r in recs),
           "draws_from_advantage": sum(r["result"] == "draw" for r in recs), "with_turn": len(turned)}
    cnt = lambda key, vals: {v: sum(r.get(key) == v for r in turned) for v in vals}
    ph = ("opening", "middlegame", "endgame")
    out["turn_phase"] = cnt("turn_phase", ph)
    out["decisive_phase"] = {v: sum(r.get("decisive_phase") == v for r in recs) for v in ph}
    out["turn_to_decisive"] = {f"{x}->{y}": sum(r.get("turn_phase") == x and r.get("decisive_phase") == y for r in turned)
                               for x in ph for y in ph}
    out["turn_to_decisive"] = {k: v for k, v in out["turn_to_decisive"].items() if v}
    out["primary"] = {}
    for r in turned:
        out["primary"][r.get("primary", "other")] = out["primary"].get(r.get("primary", "other"), 0) + 1
    out["flags"] = {}
    for r in turned:
        for k, v in r["flags"].items():
            out["flags"][k] = out["flags"].get(k, 0) + int(bool(v))
    return out


if __name__ == "__main__":
    main()
