"""E1 pipeline for the Parallel Compression Lab (pcl/lab.py): the fitness hierarchy as a funnel.

  static    packed+xz bytes and eval MAE on the search positions        (screening; the search's own data)
  phase     MAE per phase on held-out positions, relative to INT8        (opening/middlegame/endgame weigh equally)
  decision  same best move as the original on 1,119 clear-decision positions (held-out)
  prelim    100 game pairs vs the original, exploration seed
  confirm   2 x 200 game pairs vs the original with reserved seeds no exploration stage may use;
            every finalist plays the same openings (matched conditions) -> Hall of Fame

Elimination is per size budget AND per population, so the evolved layouts, the hand
layout and the reference nets each send their best to the matches (equal-budget comparison).

python3 e1/pcl_e1.py seed --lab /tmp/clw/lab1      # register datasets, add candidates
python3 e1/pcl_e1.py run  --lab /tmp/clw/lab1 --cpu 4
python3 e1/pcl_e1.py show --lab /tmp/clw/lab1
python3 e1/pcl_e1.py job ...                        # (internal) one job in its own process
"""

from __future__ import annotations

import argparse
import json
import lzma
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pcl import lab as pcl  # noqa: E402

SF = os.environ.get("PCL_SF", "/tmp/sf18/src/stockfish")
NET = os.environ.get("PCL_NET", "/tmp/nets/nn-37f18f62d772.nnue")
FASTCHESS = os.environ.get("PCL_FASTCHESS", "/tmp/fastchess/fastchess")
CLW = os.environ.get("PCL_CLW", "/tmp/clw")

BUDGETS = [750_000, 1_000_000, 1_250_000, 1_500_000]
CONFIRM_SEEDS = [100001, 100002]
# Untouched until a winner is picked from the confirmation results: that winner (and only it)
# is then re-measured on these seeds, so the reported final number carries no selection bias.
FINAL_SEEDS = [200001, 200002]

STAGES = [
    {"name": "static", "kind": "static", "metric": "mae", "keep": 6, "per_population": True, "need": {"cpu": 1}},
    {"name": "phase", "kind": "phase", "metric": "phase_score", "keep": 3, "per_population": True, "need": {"cpu": 1}},
    {"name": "decision", "kind": "decision", "metric": "agree", "higher": True, "keep": 2, "per_population": True,
     "need": {"cpu": 1}},
    {"name": "prelim", "kind": "match", "metric": "elo", "higher": True, "keep": 1, "per_population": True,
     "need": {"cpu": 1}, "seeds": [11], "params": {"pairs": 100}},
    {"name": "confirm", "kind": "match", "metric": "elo", "higher": True, "keep": 1, "per_population": True,
     "need": {"cpu": 1}, "seeds": CONFIRM_SEEDS, "heldout": True, "params": {"pairs": 200}},
]


# ---------------------------------------------------------------- handlers (lab side)
def _sub(lab, c, st, seed, wd):
    spec = {"kind": st["kind"], "genome": c["genome"], "workdir": wd, "seed": seed, "params": st.get("params", {}),
            "datasets": {n: lab.dataset(n, need) for n, need in NEEDS[st["kind"]].items()}}
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "job", json.dumps(spec)],
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])
    return json.loads(p.stdout.strip().splitlines()[-1])


NEEDS = {"static": {"search_positions": "search"},
         "phase": {"heldout_positions": "heldout", "int8_reference": "heldout"},
         "decision": {"decisions": "heldout"},
         "match": {"book": "heldout"}}
HANDLERS = {k: _sub for k in NEEDS}


def pool(lab, st, c, parts):
    from e1.site import combine
    m = combine(parts)
    per = {str(p.get("seed")): {"elo": p["elo"], "elo_err": p["elo_err"], "games": p["games"]} for p in parts}
    return {"elo": m["elo_b_vs_a"], "elo_err": m["elo_err"], "games": m["games"], "ptnml": m["ptnml"],
            "seeds": [p.get("seed") for p in parts], "per_seed": per}


# ---------------------------------------------------------------- job side (own process)
def _net_for(spec):
    """Path of the candidate's Stockfish net (built from its genome once) and its packed+xz bytes."""
    g, wd = spec["genome"], spec["workdir"]
    if "prebuilt" in g:
        return g["net"], len(lzma.compress(open(g["nqc"], "rb").read(), preset=9 | lzma.PRESET_EXTREME))
    path = os.path.join(wd, "net.nnue")
    meta = os.path.join(wd, "build.json")
    if not os.path.exists(meta):
        from e1 import evo
        from nnuec import pack, sf18
        from e1.variants import from_container
        prob = evo.Problem(NET, os.path.join(CLW, "usage_small_calib.npy"), spec["datasets"].get("search_positions") or
                           os.path.join(CLW, "positions-search.tsv"), os.path.join(CLW, "sens-ternary.npz"))
        net, entries, tier = prob.build(g)
        blob = pack.pack(entries)
        open(os.path.join(wd, "net.nqc"), "wb").write(blob)
        back = from_container(prob.base, blob)
        if any((back.t[k] != net.t[k]).any() for k in net.t):
            raise RuntimeError("pack -> unpack round trip is not exact")
        name = sf18.save(net, path)
        json.dump({"sf_name": name, **pack.size_report(entries)}, open(meta, "w"))
    return path, json.load(open(meta))["packed_xz_bytes"]


def _evals(net_path, fens):
    import chess
    import torch
    from nnuec import sf18
    from e1b.smallnet import SmallNet, batch_features
    torch.set_num_threads(1)
    feats = batch_features([chess.Board(f) for f in fens], sf18)
    p, q = SmallNet(sf18.load(net_path).t).forward_int(*feats)
    return ((125 * p + 131 * q) / 128).double()


def job(spec):
    k, ds = spec["kind"], spec["datasets"]
    net, nbytes = _net_for(spec)
    if k == "static":
        fens = [l.rstrip("\n").split("\t")[1] for l in open(ds["search_positions"])]
        err = (_evals(net, fens) - _evals(NET, fens)).abs()
        return {"bytes": nbytes, "mae": float(err.mean()), "p90": float(err.quantile(0.9))}
    if k == "phase":
        rows = [l.rstrip("\n").split("\t") for l in open(ds["heldout_positions"])]
        ref = json.load(open(ds["int8_reference"]))
        err = (_evals(net, [f for _, f in rows]) - _evals(NET, [f for _, f in rows])).abs()
        out = {"bytes": nbytes}
        for ph in ("opening", "middlegame", "endgame"):
            idx = [i for i, (p, _) in enumerate(rows) if p == ph]
            out[f"mae_{ph}"] = float(err[idx].mean())
        out["phase_score"] = sum(out[f"mae_{p}"] / ref[f"mae_{p}"] for p in ("opening", "middlegame", "endgame")) / 3
        return out
    if k == "decision":
        from e1 import decisions
        a = argparse.Namespace(sf=SF, net="small", nnue=net, set=ds["decisions"])
        r = decisions.test(a)
        return {"bytes": nbytes, "agree": r["all"], **{f"agree_{p}": r[p] for p in ("opening", "middlegame", "endgame")}}
    if k == "match":
        out = os.path.join(spec["workdir"], f"match-{spec['seed']}")
        p = subprocess.run([sys.executable, os.path.join(HERE, "match.py"), "--sf", SF, "--fastchess", FASTCHESS,
                            "--book", ds["book"], "--a", f"K0={NET}", "--b", f"C={net}", "--net", "small",
                            "--pairs", str(spec["params"]["pairs"]), "--conc", "1", "--seed", str(spec["seed"]),
                            "--out", out], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-800:])
        r = json.load(open(os.path.join(out, "result.json")))
        from e1.site import combine
        m = combine([r])
        return {"bytes": nbytes, "elo": m["elo_b_vs_a"], "elo_err": m["elo_err"], "seed": spec["seed"],
                **{x: r[x] for x in ("games", "wins", "losses", "draws", "ptnml")}}
    raise ValueError(k)


# ---------------------------------------------------------------- seeding
def int8_reference(path):
    """Per-phase MAE of plain INT8 (K2) on the held-out positions: the yardstick for phase_score."""
    if os.path.exists(path):
        return
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(CLW, "positions-v1.tsv"))]
    err = (_evals(os.path.join(CLW, "run1/small/K2/net.nnue"), [f for _, f in rows]) - _evals(NET, [f for _, f in rows])).abs()
    out = {f"mae_{ph}": float(err[[i for i, (p, _) in enumerate(rows) if p == ph]].mean())
           for ph in ("opening", "middlegame", "endgame")}
    json.dump(out, open(path, "w"))


def front_genomes(path, per_budget=25):
    rows = [json.loads(l) for l in open(path)]
    out = []
    lo = 0
    for b in BUDGETS:
        band = sorted((r for r in rows if lo < r["bytes"] <= b), key=lambda r: r["mae"])
        out += [r["genome"] for r in band[:per_budget]]
        lo = b
    return out


def hand_layouts():
    """Sensitivity-informed hand rule, one knob tuned to each budget: rank rows by summed
    decision impact; int8 / int4 / ternary tiers; the 10% highest-peak rows (rare but
    decisive) never go below int4; group 64; PSQT int8."""
    from e1 import evo
    prob = evo.Problem(NET, os.path.join(CLW, "usage_small_calib.npy"), os.path.join(CLW, "positions-search.tsv"),
                       os.path.join(CLW, "sens-ternary.npz"))
    from nnuec import pack
    g0 = lambda c: {"cuts": [round(c, 4), round(min(c + 0.3, 0.999), 4)], "schemes": ["int8", "int4", "ternary"],
                    "group": 64, "psqt": "int8", "imp": "impact", "floor": {"peak_q": 0.9, "tier": 1}}
    size = lambda g: pack.size_report(prob.build(g)[1])["packed_xz_bytes"]
    out = []
    for b in BUDGETS:
        lo, hi = 0.0, 0.7
        if size(g0(lo)) > b:
            print(f"hand layout cannot reach {b} bytes")
            continue
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if size(g0(mid)) <= b else (lo, mid)
        out.append(g0(lo))
        print(f"hand layout for {b}: cuts {g0(lo)['cuts']} -> {size(g0(lo))} bytes")
    return out


def seed(a):
    os.makedirs(a.lab, exist_ok=True)
    L = pcl.Lab(os.path.join(a.lab, "lab.db"), sys.modules[__name__])
    ref = os.path.join(a.lab, "int8_reference.json")
    int8_reference(ref)
    L.register_dataset("search_positions", os.path.join(CLW, "positions-search.tsv"), "search")
    L.register_dataset("heldout_positions", os.path.join(CLW, "positions-v1.tsv"), "heldout")
    L.register_dataset("int8_reference", ref, "heldout")
    L.register_dataset("decisions", os.path.join(CLW, "decisions-v1.json"), "heldout")
    L.register_dataset("book", os.path.join(CLW, "book/UHO_Lichess_4852_v1.epd"), "heldout")
    n = 0
    for pop, runs in (("evo-activity", ["evo-s0", "evo-s1"]), ("evo-sensitivity", ["evo2-s0", "evo2-s1"])):
        for r in runs:
            for g in front_genomes(os.path.join(CLW, r, "evals.jsonl"), a.per_budget):
                L.add_candidate(pop, g, note=f"from {r}")
                n += 1
    for g in hand_layouts():
        L.add_candidate("hand-sensitivity", g)
        n += 1
    for name, d in (("U1", "run1/small/U1"), ("U2", "run1/small/U2"), ("Q4", "qat-q4"), ("Q5", "qat-q5")):
        p = os.path.join(CLW, d)
        nqc = os.path.join(p, "net.nqc")
        if os.path.exists(nqc):
            L.add_candidate("reference", {"prebuilt": name, "net": os.path.join(p, "net.nnue"), "nqc": nqc})
            n += 1
    print(f"{n} candidates proposed")


def show(a):
    L = pcl.Lab(os.path.join(a.lab, "lab.db"), sys.modules[__name__])
    lb = L.leaderboard()
    counts = {}
    for r in lb:
        counts[(r["stage"], r["status"])] = counts.get((r["stage"], r["status"]), 0) + 1
    print(json.dumps({f"{s}/{t}": v for (s, t), v in sorted(counts.items())}))
    for r in lb:
        if r["status"] in ("champion",) or r["stage"] in ("prelim", "confirm"):
            print(r["id"], r["population"], r["budget"], r["bytes"], r["stage"], r["status"],
                  {s: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "ptnml"}
                   for s, m in r["results"].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["seed", "run", "show", "job"])
    ap.add_argument("spec", nargs="?")
    ap.add_argument("--lab")
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--per-budget", type=int, default=25)
    a = ap.parse_args()
    if a.cmd == "job":
        print(json.dumps(job(json.loads(a.spec))))
    elif a.cmd == "seed":
        seed(a)
    elif a.cmd == "run":
        L = pcl.Lab(os.path.join(a.lab, "lab.db"), sys.modules[__name__])
        pcl.run(L, {"cpu": a.cpu})
        show(a)
    else:
        show(a)


if __name__ == "__main__":
    main()
