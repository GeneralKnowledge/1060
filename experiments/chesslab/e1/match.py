"""Run a fixed-condition match between two Stockfish 18 configurations with fastchess.

Conditions (fixed so results are comparable across runs and machines):
  * same Stockfish 18 binary (chesslab patch), Threads=1, Hash=16
  * fixed nodes per move (removes CPU speed and load from the comparison:
    the match measures knowledge, not speed; speed is measured separately)
  * UHO_Lichess_4852_v1 openings, random order with a fixed seed, each opening
    played twice with colours reversed (game pairs -> pentanomial statistics)
  * CHESSLAB_NET forces Stockfish to use only the big or only the small net

Usage: python3 e1/match.py --sf SF --a NAME=NET.nnue --b NAME=NET.nnue --net small
       [--nodes 20000] [--pairs 200] [--conc 4] [--seed 1] --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import time


def wrapper(path: str, sf: str, net_mode: str) -> str:
    with open(path, "w") as f:
        f.write(f"#!/bin/sh\nCHESSLAB_NET={net_mode} exec {sf} \"$@\"\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


def parse(text: str) -> dict:
    res = {}
    m = re.findall(r"Elo: (\S+) \+/- (\S+), nElo: (\S+) \+/- (\S+)", text)
    if m:
        e, ee, n, ne = (x.rstrip(",") for x in m[-1])
        res.update(elo=float(e), elo_err=float(ee), nelo=float(n), nelo_err=float(ne))
    m = re.findall(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+), Points: ([\d.]+)", text)
    if m:
        g, w, l, d, p = m[-1]
        res.update(games=int(g), wins=int(w), losses=int(l), draws=int(d), points=float(p))
    m = re.findall(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]", text)
    if m:
        res["ptnml"] = [int(x) for x in m[-1]]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", required=True)
    ap.add_argument("--fastchess", default="fastchess")
    ap.add_argument("--book", required=True)
    ap.add_argument("--a", required=True, help="NAME=path/to/net.nnue (the reference)")
    ap.add_argument("--b", required=True, help="NAME=path/to/net.nnue (the candidate)")
    ap.add_argument("--net", choices=["small", "big", "auto"], required=True)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sprt", default="", help="e.g. 'elo0=-10 elo1=0 alpha=0.05 beta=0.05'")
    ap.add_argument("--auto-small", default="", help="small net for engines in auto (stock) mode")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engines = []
    for spec in (a.a, a.b):
        # NAME=net[@mode]: an optional per-engine net mode overrides --net (e.g. a shared stock opponent)
        name, net = spec.split("=", 1)
        mode = a.net
        if "@" in net:
            net, mode = net.rsplit("@", 1)
        w = wrapper(os.path.join(a.out, "sf.sh" if mode == a.net else f"sf-{mode}.sh"), os.path.abspath(a.sf), mode)
        opt = "EvalFileSmall" if mode == "small" else "EvalFile"
        engines += ["-engine", f"cmd={w}", f"name={name}", f"option.{opt}={os.path.abspath(net)}"]
        if mode == "auto" and a.auto_small:
            engines += [f"option.EvalFileSmall={os.path.abspath(a.auto_small)}"]
    cmd = [a.fastchess, *engines,
           "-each", "tc=inf", f"nodes={a.nodes}", "option.Threads=1", "option.Hash=16",
           "-openings", f"file={a.book}", "format=epd", "order=random", "-srand", str(a.seed),
           "-games", "2", "-rounds", str(a.pairs), "-repeat", "-concurrency", str(a.conc),
           "-report", "penta=true", "-ratinginterval", "50",
           "-pgnout", f"file={os.path.join(a.out, 'games.pgn')}", "nodes=true",
           "-recover"]
    if a.sprt:
        cmd += ["-sprt", *a.sprt.split()]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    open(os.path.join(a.out, "fastchess.log"), "w").write(log)
    res = parse(log)
    res.update(a=a.a.split("=")[0], b=a.b.split("=")[0], net=a.net, nodes=a.nodes,
               pairs=a.pairs, seed=a.seed, seconds=round(time.time() - t, 1),
               sprt=a.sprt or None, cmd=" ".join(cmd))
    # Elo is reported from the first engine's point of view; store the candidate's view.
    for k in ("elo", "nelo"):
        if k in res:
            res[f"{k}_b_vs_a"] = -res[k]
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "cmd"}))


if __name__ == "__main__":
    main()
