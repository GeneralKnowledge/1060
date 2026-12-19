"""Chess workloads for the Parallel Compression Lab concurrency benchmark (pcl/bench.py).

Each worker does a fixed amount of the real E1 work on one thread and prints
{"units": n, "sec": loop_seconds, "setup": setup_seconds} as its last line:

  search      Stockfish 18 small net, go nodes 20000 on 120 positions         (positions)
  evals       Stockfish rawevals (static eval, no search) on 9000 positions    (evals)
  candidates  evolution-search candidate builds + exact integer evals          (candidates)
  train       QAT distillation steps, batch 4096 (CPU, or CUDA with PCL_DEVICE) (steps)
  games       fastchess K0 vs K0, 20000 nodes per move, concurrency 1          (games)

Paths come from PCL_SF, PCL_NET, PCL_FASTCHESS, PCL_BOOK, PCL_POSITIONS, PCL_SEARCH_POS,
PCL_DATA, PCL_USAGE, PCL_SENS (defaults: the cloud work dir /tmp/clw layout).

python3 e1/pcl_work.py search --seed 3
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

E = lambda k, d: os.environ.get(k, d)
SF = E("PCL_SF", "/tmp/sf18/src/stockfish")
NET = E("PCL_NET", "/tmp/nets/nn-37f18f62d772.nnue")
FASTCHESS = E("PCL_FASTCHESS", "/tmp/fastchess/fastchess")
BOOK = E("PCL_BOOK", "/tmp/clw/book/UHO_Lichess_4852_v1.epd")
POSITIONS = E("PCL_POSITIONS", "/tmp/clw/positions-v1.tsv")
SEARCH_POS = E("PCL_SEARCH_POS", "/tmp/clw/positions-search.tsv")
DATA = E("PCL_DATA", "/tmp/clw/distill-v3.npz")
USAGE = E("PCL_USAGE", "/tmp/clw/usage_small_calib.npy")
SENS = E("PCL_SENS", "/tmp/clw/sens-ternary.npz")


def fens(path, n, seed):
    lines = [l.rstrip("\n").split("\t")[1] for l in open(path)]
    random.Random(seed).shuffle(lines)
    return lines[:n]


def w_search(seed, n=120, nodes=20000):
    from e1.decisions import Engine
    t0 = time.time()
    e = Engine(SF, "small", NET)
    fs = fens(POSITIONS, n, seed)
    setup = time.time() - t0
    t = time.time()
    for f in fs:
        e.go(f, nodes, 1)
    sec = time.time() - t
    e.close()
    return {"units": n, "sec": sec, "setup": setup, "nodes": n * nodes}


def w_evals(seed, n=9000):
    t = time.time()
    fs = fens(POSITIONS, n, seed)
    with tempfile.NamedTemporaryFile("w", suffix=".fen", delete=False) as f:
        f.write("\n".join(fs) + "\n")
    cmds = f"setoption name EvalFileSmall value {NET}\nisready\nrawevals {f.name}\nquit\n"
    out = subprocess.run([SF], input=cmds, capture_output=True, text=True, env=dict(os.environ, CHESSLAB_NET="small")).stdout
    os.unlink(f.name)
    got = sum(1 for l in out.splitlines() if len(l.split()) == 4 and l.split()[0].lstrip("-").isdigit())
    if got != n:
        raise SystemExit(f"rawevals returned {got}/{n}")
    return {"units": n, "sec": time.time() - t, "setup": 0.0}


def w_candidates(seed, n=6):
    import torch
    torch.set_num_threads(int(E("PCL_TORCH_THREADS", "1")))
    from e1 import evo
    t0 = time.time()
    prob = evo.Problem(NET, USAGE, SEARCH_POS, SENS if os.path.exists(SENS) else None)
    rng = random.Random(seed)
    gs = [evo.random_genome(rng) for _ in range(n)]
    setup = time.time() - t0
    t = time.time()
    for g in gs:
        prob.evaluate(g)
    return {"units": n, "sec": time.time() - t, "setup": setup}


def w_train(seed, steps=20, batch=4096):
    import numpy as np
    import torch
    torch.set_num_threads(int(E("PCL_TORCH_THREADS", "1")))
    from e1b.train import PAD, Student, blend
    from nnuec import sf18
    dev = E("PCL_DEVICE", "cpu")
    t0 = time.time()
    d = np.load(DATA)
    W = torch.from_numpy(d["W"].astype(np.int64)); W[W < 0] = PAD
    B = torch.from_numpy(d["B"].astype(np.int64)); B[B < 0] = PAD
    stm = torch.from_numpy(d["stm"].astype(np.int64)); bucket = torch.from_numpy(d["bucket"].astype(np.int64))
    tgt = torch.from_numpy(blend(d["psqt"].astype(np.float32), d["pos"].astype(np.float32)))
    base = sf18.load(NET)
    m = Student(base.t, "ternary", 64).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    setup = time.time() - t0
    t = time.time()
    for _ in range(steps):
        idx = torch.randint(len(tgt), (batch,), generator=g)
        p, q = m(W[idx].to(dev), B[idx].to(dev), stm[idx].to(dev), bucket[idx].to(dev))
        loss = ((torch.sigmoid(blend(p, q) / 400) - torch.sigmoid(tgt[idx].to(dev) / 400)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if dev != "cpu":
        torch.cuda.synchronize()
    return {"units": steps, "sec": time.time() - t, "setup": setup, "positions": steps * batch}


def w_games(seed, pairs=5, nodes=20000):
    out = tempfile.mkdtemp(prefix="pclg")
    wrap = os.path.join(out, "sf.sh")
    open(wrap, "w").write(f"#!/bin/sh\nCHESSLAB_NET=small exec {SF} \"$@\"\n")
    os.chmod(wrap, 0o755)
    cmd = [FASTCHESS]
    for name in ("a", "b"):
        cmd += ["-engine", f"cmd={wrap}", f"name={name}", f"option.EvalFileSmall={NET}"]
    cmd += ["-each", "tc=inf", f"nodes={nodes}", "option.Threads=1", "option.Hash=16",
            "-openings", f"file={BOOK}", "format=epd", "order=random", "-srand", str(seed),
            "-games", "2", "-rounds", str(pairs), "-repeat", "-concurrency", "1", "-recover"]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(p.stdout[-500:] + p.stderr[-500:])
    return {"units": 2 * pairs, "sec": time.time() - t, "setup": 0.0}


KINDS = {"search": (w_search, "positions"), "evals": (w_evals, "evals"), "candidates": (w_candidates, "candidates"),
         "train": (w_train, "steps"), "games": (w_games, "games")}

WORKLOADS = {k: {"cmd": [sys.executable, os.path.abspath(__file__), k, "--seed", "{seed}"], "unit": u, "cwd": ROOT}
             for k, (_, u) in KINDS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=list(KINDS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r = KINDS[a.kind][0](a.seed)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))


if __name__ == "__main__":
    main()
