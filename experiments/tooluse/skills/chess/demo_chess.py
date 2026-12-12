#!/usr/bin/env python3
"""Play a short game through the governed runtime and (with --url) let the model add the personality: for each
bot move, the model gets the skill's facts and writes the Discord message. The opponent plays a fixed opening
line that walks into well-known traps, then Stockfish's weak random-ish moves.
  python3 demo_chess.py                      # facts only (no model)
  python3 demo_chess.py --url http://127.0.0.1:8391 --moves 8
Prints each message; writes demo.jsonl to --out."""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from runtime import Policy, Registry, Runtime  # noqa: E402
from tool import chess_tools  # noqa: E402

PERSONA = """You are Bonsai, playing chess in a Discord channel as yourself. Your style: push pawns whenever you sensibly can, always look for traps, and still play to win. Write ONE short Discord message (2-4 sentences) about the last two moves, using only the facts given: name the opening if there is one, say if the opponent's move was good or a mistake and why (better_was), explain your move and its idea (style_reasons, traps_set, expected_line) in plain words, and add a bit of playful personality. Never invent moves or evaluations that are not in the facts. These are your moves: talk about them as your own play and your own ideas. If the facts have a plan (a piece you are hunting), taunt about it like a cheeky human player, following its taunt_idea and status; count the pieces you have taken. Do not reveal the trap move itself if you set one; hint at it."""


def chat(url, facts):
    body = {"messages": [{"role": "system", "content": PERSONA}, {"role": "user", "content": json.dumps(facts)}],
            "temperature": 0.7, "seed": 1, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip(), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--moves", type=int, default=8)
    ap.add_argument("--out", default="/tmp/chess-demo")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CHESS_DIR", str(out / "games"))
    reg = Registry()
    for t in chess_tools():
        reg.register(t)
    pol = Policy(())
    rt = Runtime(reg, pol)
    r = rt.execute("chess_new_game", {"opponent": "Ada", "bot_colour": "black"})
    print("without the grant:", r.status, (r.error or {}).get("code"))
    pol.grant("games.play", {"by": "Reuben", "human": True, "reason": "chess skill approved (demo)"})
    r = rt.execute("chess_new_game", {"opponent": "Ada", "bot_colour": "black", "style": "pawns_and_traps"})
    gid = r.output["game"]["game_id"]
    line = ["e4", "Nf3", "Bc4", "Nxe5", "Bxf7+", "Qh5", "d3", "Nc3"]   # greedy, trap-prone play
    rng = random.Random(3)
    f = open(out / "demo.jsonl", "w")
    for i in range(a.moves):
        mv = line[i] if i < len(line) else None
        st = rt.execute("chess_state", {"game_id": gid}).output
        if st["result"]:
            break
        if mv is None:
            mv = "?"
        r = rt.execute("chess_move", {"game_id": gid, "move": mv})
        if r.status != "ok":   # the scripted move is illegal in this game: a random legal one instead
            import chess
            b = chess.Board(st["game"]["fen"])
            mv = b.san(rng.choice(list(b.legal_moves)))
            r = rt.execute("chess_move", {"game_id": gid, "move": mv})
        if r.status != "ok":
            print("move failed:", r.error)
            break
        o = r.output
        facts = {k: o.get(k) for k in ("opponent_move", "bot_move", "result")}
        facts["opening"] = o["game"]["opening"]
        facts["moves"] = o["game"]["moves"]
        msg, dt = chat(a.url, facts) if a.url else ("(no model)", 0)
        rec = {"ply": i, "facts": facts, "message": msg, "model_s": round(dt, 1)}
        f.write(json.dumps(rec) + "\n")
        print(f"\n--- {o['game']['moves']}")
        print(f"facts: opp {facts['opponent_move']['move']} ({facts['opponent_move']['quality']}"
              f"{', trap!' if facts['opponent_move']['fell_into_trap'] else ''}); bot {facts.get('bot_move', {}).get('move')} "
              f"{facts.get('bot_move', {}).get('style_reasons')} traps {facts.get('bot_move', {}).get('traps_set')} "
              f"plan {(facts.get('bot_move') or {}).get('plan')}")
        print(f"bonsai: {msg}")
        if o.get("result"):
            print("result:", o["result"])
            break
    print("\naudit chain ok:", all([rt.audit.events]) and __import__("runtime").AuditLog.verify(rt.audit.events))


if __name__ == "__main__":
    main()
