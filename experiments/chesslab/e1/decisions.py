"""Decision test: in positions where the right move clearly matters, does a compressed
net still choose the original's move?

Build: the original net (forced, fixed nodes, MultiPV 2) analyses held-out positions;
a position is kept when its best move beats the second by >= --gap internal-cp-ish
units and the game is still open (|score| <= --open). Test: the candidate plays one
move per position at the same nodes; we report agreement overall and per phase.

python3 e1/decisions.py build --sf SF --net small --nnue ORIG --positions P.tsv --out D.json
python3 e1/decisions.py test  --sf SF --net small --nnue CAND --set D.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess


class Engine:
    def __init__(self, sf, net_mode, nnue):
        env = dict(os.environ, CHESSLAB_NET=net_mode)
        self.p = subprocess.Popen([sf], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
        opt = "EvalFileSmall" if net_mode == "small" else "EvalFile"
        self.send(f"setoption name {opt} value {nnue}")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 16")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def go(self, fen, nodes, multipv=1):
        self.send("ucinewgame")
        self.send(f"setoption name MultiPV value {multipv}")
        self.send("isready")
        while self.p.stdout.readline().strip() != "readyok":
            pass
        self.send(f"position fen {fen}")
        self.send(f"go nodes {nodes}")
        lines = {}
        while True:
            line = self.p.stdout.readline()
            if line.startswith("info") and " multipv " in line and " score " in line:
                m = re.search(r"multipv (\d+) .*score (cp|mate) (-?\d+).* pv (\S+)", line)
                if m:
                    k, kind, v, mv = int(m[1]), m[2], int(m[3]), m[4]
                    lines[k] = (v if kind == "cp" else (100000 - abs(v)) * (1 if v > 0 else -1), mv)
            if line.startswith("bestmove"):
                return line.split()[1], lines

    def close(self):
        self.send("quit")
        self.p.wait()


def build(a):
    e = Engine(a.sf, a.net, a.nnue)
    out = []
    for line in open(a.positions):
        phase, fen = line.rstrip("\n").split("\t")
        if a.phases and phase not in a.phases:
            continue
        best, lines = e.go(fen, a.nodes, 2)
        if 1 in lines and 2 in lines:
            s1, s2 = lines[1][0], lines[2][0]
            if s1 - s2 >= a.gap and abs(s1) <= a.open:
                out.append({"fen": fen, "phase": phase, "best": best, "gap": s1 - s2, "score": s1})
        if len(out) >= a.max:
            break
    e.close()
    json.dump({"nodes": a.nodes, "gap": a.gap, "open": a.open, "positions": out}, open(a.out, "w"))
    print(f"{len(out)} decision positions")


def test(a):
    d = json.load(open(a.set))
    e = Engine(a.sf, a.net, a.nnue)
    res = {"all": [0, 0]}
    for p in d["positions"]:
        mv, _ = e.go(p["fen"], d["nodes"], 2)  # same search as build, so K0 scores 100%
        ok = int(mv == p["best"])
        for k in ("all", p["phase"]):
            res.setdefault(k, [0, 0])
            res[k][0] += ok
            res[k][1] += 1
    e.close()
    out = {k: round(v[0] / v[1], 4) for k, v in res.items()}
    out["n"] = res["all"][1]
    print(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "test"])
    ap.add_argument("--sf", required=True)
    ap.add_argument("--net", default="small")
    ap.add_argument("--nnue", required=True)
    ap.add_argument("--positions")
    ap.add_argument("--phases", nargs="*", default=[])
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--gap", type=int, default=60)
    ap.add_argument("--open", type=int, default=400)
    ap.add_argument("--max", type=int, default=1000)
    ap.add_argument("--set")
    ap.add_argument("--out")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else test(a)


if __name__ == "__main__":
    main()
