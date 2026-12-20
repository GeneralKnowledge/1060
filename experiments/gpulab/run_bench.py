"""Paired benchmark, one device per call: chess NNUE evaluation + poker policy inference.

python3 run_bench.py --device cpu  --chesslab CL --net NET --pokerlab PL --out results/cpu.json
python3 run_bench.py --device cuda --chesslab CL --net NET --pokerlab PL --out results/gpu.json
python3 compare.py results/cpu.json results/gpu.json      # gates

CL = Chess Evolution Lab checkout root holding nnuec/ and e1b/ (the lab's chesslab dir).
PL = Poker Evolution Lab checkout root holding poker/, training/, results/c0_decisions.npz.
NET = Stockfish 18 small net nn-37f18f62d772.nnue (user supplied, never committed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gpulab import device, sweep  # noqa: E402

# 1-512 = what a search could hand over (user's list); larger = offline labelling / self-play analysis
CHESS_BATCHES = [1, 8, 32, 128, 512, 2048, 8192, 32768]
POKER_BATCHES = [1, 16, 64, 256, 1024, 4096, 16384, 65536]
EQUITY_BATCHES = [1, 8, 32, 128, 512, 2048, 4096, 16384]  # = simultaneous tables, one spot each 


def sf_anchor(sf: str, threads: int) -> dict:
    """Stockfish 18's own search speed: each node is one incrementally updated NNUE eval
    (mostly the big net), so 1/nps bounds what an evaluator inside search may cost."""
    out = {}
    for t in sorted({1, threads}):
        r = subprocess.run([sf, "bench", "64", str(t), "13", "default", "depth"], capture_output=True,
                           text=True, timeout=600)
        txt = r.stdout + r.stderr
        nodes = int([l for l in txt.splitlines() if l.startswith("Nodes searched")][0].split()[-1])
        nps = int([l for l in txt.splitlines() if l.startswith("Nodes/second")][0].split()[-1])
        out[f"threads_{t}"] = {"nodes": nodes, "nps": nps, "ns_per_node": round(1e9 / nps, 1)}
    r = subprocess.run([sf, "bench"], capture_output=True, text=True, timeout=600)
    sig = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("Nodes searched")]
    out["bench_signature"] = int(sig[0].split()[-1]) if sig else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all cores)")
    ap.add_argument("--chesslab", help="required unless --only poker")
    ap.add_argument("--net", help="required unless --only poker")
    ap.add_argument("--pokerlab", required=True)
    ap.add_argument("--checkpoint", default="training/checkpoints/ppo_s48.npz")
    ap.add_argument("--positions", type=int, default=50000)
    ap.add_argument("--search-dump", help="positions + engine outputs from chess_search_probe.py (real search)")
    ap.add_argument("--wide-l1", type=int, nargs="*", default=[512, 1024])
    ap.add_argument("--wide-hidden", type=int, nargs="*", default=[512, 2048])
    ap.add_argument("--max-batch", type=int, default=65536)
    ap.add_argument("--min-seconds", type=float, default=0.1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--hands", type=int, default=1_000_000)
    ap.add_argument("--equity-spots", type=int, default=4096)
    ap.add_argument("--equity-samples", type=int, nargs="*", default=[48])
    ap.add_argument("--sf", help="Stockfish 18 binary for the in-search anchor (optional)")
    ap.add_argument("--only", choices=("all", "chess", "poker"), default="all",
                    help="run one family (Kaggle: chess on one T4, poker on the other)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.only != "poker" and not (a.chesslab and a.net):
        ap.error("--chesslab and --net are required unless --only poker")

    threads = a.threads or os.cpu_count()
    device.deterministic(0, threads)
    dev = device.pick(a.device)
    t_start = time.time()
    res = {"schema": "gpulab-bench/1", "fingerprint": device.fingerprint(dev),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}

    from workloads.chess_nnue import ChessNNUE
    from workloads.poker_policy import PokerPolicy
    cb = [b for b in CHESS_BATCHES if b <= a.max_batch]
    pb = [b for b in POKER_BATCHES if b <= a.max_batch]
    kw = dict(min_seconds=a.min_seconds, repeats=a.repeats)

    def go(wl, batches, extra=None):
        t0 = time.perf_counter()
        r = sweep.run(wl, dev, batches, **kw)
        r["seconds"] = round(time.perf_counter() - t0, 1)
        if extra:
            r.update(extra)
        res["runs"].append(r)
        ok = all(v["correctness"]["pass"] for v in r["variants"].values())
        best = {k: max(x["e2e_items_per_s"] for x in v["sweep"]) for k, v in r["variants"].items()}
        print(f"{r['workload']}: correctness {'PASS' if ok else 'FAIL'}; best e2e items/s {best}", flush=True)

    if a.only in ("all", "chess"):
        go(ChessNNUE(a.chesslab, net=a.net, positions=a.positions, search_dump=a.search_dump), cb)
        for l1 in a.wide_l1:
            go(ChessNNUE(a.chesslab, l1=l1, positions=min(a.positions, 16384), variants=("exact",)), cb)
    if a.only == "chess":
        a.wide_hidden, a.equity_samples, a.hands = [], [], 0
    ck = a.checkpoint if os.path.isabs(a.checkpoint) else os.path.join(a.pokerlab, a.checkpoint)
    if a.only != "chess":
        pp = PokerPolicy(a.pokerlab, ck)
        go(pp, pb, {"golden": pp.golden(), "decision_cost_cpu": pp.equity_context() if dev.type == "cpu" else None})
    for h in a.wide_hidden:
        go(PokerPolicy(a.pokerlab, ck, hidden=h, variants=("fp32", "fp16")), pb)
    from workloads.poker_hands import Equity, HandEval
    if a.hands:
        go(HandEval(a.pokerlab, hands=a.hands), pb)
    for s_ in a.equity_samples:
        go(Equity(a.pokerlab, spots=a.equity_spots, samples=s_), [b for b in EQUITY_BATCHES if b <= a.equity_spots])
    if a.sf and dev.type == "cpu":
        res["stockfish_anchor"] = sf_anchor(a.sf, threads)
        print("stockfish anchor", res["stockfish_anchor"], flush=True)
    res["seconds"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
