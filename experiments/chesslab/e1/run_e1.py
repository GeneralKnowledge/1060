"""E1 driver: build every variant of one Stockfish 18 net, measure size, eval error,
speed and memory, and play a fixed-condition match against the original.

python3 e1/run_e1.py --net small|big --variants K0,K2,... --pairs 100 --work DIR
Writes DIR/<net>/<variant>/{net.nnue, stats.json, evalerr.json, bench.json, match/}
and appends one line per variant to DIR/results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from e1 import evalerr, variants  # noqa: E402
from nnuec import sf18  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def bench(sf: str, net_mode: str, big: str, small: str) -> dict:
    """nps over Stockfish's bench positions (1 thread, depth 13) + peak RSS."""
    env = dict(os.environ, CHESSLAB_NET=net_mode)
    cmds = (f"setoption name EvalFile value {big}\nsetoption name EvalFileSmall value {small}\n"
            "bench 16 1 13 default depth\nquit\n")
    p = subprocess.Popen([sf], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    p.stdin.write(cmds)
    p.stdin.close()
    txt = p.stdout.read()
    _, _, ru = os.wait4(p.pid, 0)
    nps = re.findall(r"Nodes/second\s*:\s*(\d+)", txt)
    nodes = re.findall(r"Nodes searched\s*:\s*(\d+)", txt)
    return {"nps": int(nps[-1]) if nps else None, "bench_nodes": int(nodes[-1]) if nodes else None,
            "peak_rss_mb": round(ru.ru_maxrss / 1024, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=["small", "big"], required=True)
    ap.add_argument("--variants", default=",".join(variants.VARIANTS))
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--fastchess", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--nets", required=True, help="dir with the two original SF18 nets")
    ap.add_argument("--work", required=True)
    ap.add_argument("--skip-match", action="store_true")
    ap.add_argument("--prebuilt", nargs="*", default=[],
                    help="NAME=DIR with net.nnue + train.json (e.g. from e1b/train.py)")
    ap.add_argument("--usage", help="npy of per-feature activation counts (for tiered variants)")
    a = ap.parse_args()

    orig = {"big": os.path.join(a.nets, evalerr.BIG), "small": os.path.join(a.nets, evalerr.SMALL)}
    base = sf18.load(orig[a.net])
    phases, fens = evalerr.load_positions(a.positions)
    ref_raw = evalerr.raw_evals(a.sf, fens, orig["big"], orig["small"])
    k0_path = os.path.join(a.work, a.net, "K0", "net.nnue")

    jobs = [(v, None) for v in a.variants.split(",") if v] + [tuple(p.split("=", 1)) for p in a.prebuilt]
    for v, pre in jobs:
        d = os.path.join(a.work, a.net, v)
        os.makedirs(d, exist_ok=True)
        t = time.time()
        path = os.path.join(d, "net.nnue")
        if pre:
            tj = json.load(open(os.path.join(pre, "train.json")))
            net = sf18.load(os.path.join(pre, "net.nnue"))
            stats = {"packed_bytes": tj["packed_bytes"], "packed_xz_bytes": tj["packed_xz_bytes"],
                     "tensors": {}, "train": {k: tj["args"][k] for k in ("scheme", "group", "epochs", "tiers", "psqt8") if k in tj["args"]}}
        else:
            imp = {"ft.psq": __import__("numpy").load(a.usage)} if a.usage else None
            net, stats = variants.build(base, variants.VARIANTS[v], imp)
        stats["sf_name"] = sf18.save(net, path)
        stats["sf_file_bytes"] = os.path.getsize(path)
        stats["build_seconds"] = round(time.time() - t, 1)
        entries = stats.pop("_entries", None)
        if entries is not None:                   # the packed container is the artefact
            blob = __import__("nnuec.pack", fromlist=["pack"]).pack(entries)
            open(os.path.join(d, "net.nqc"), "wb").write(blob)
            rebuilt = variants.from_container(base, blob)
            stats["roundtrip_exact"] = sf18.serialize(rebuilt) == sf18.serialize(net)
            if not stats["roundtrip_exact"]:
                raise SystemExit(f"{v}: container does not reproduce the tested net")
        json.dump(stats, open(os.path.join(d, "stats.json"), "w"), indent=1)

        big = path if a.net == "big" else orig["big"]
        small = path if a.net == "small" else orig["small"]
        cand_raw = evalerr.raw_evals(a.sf, fens, big, small)
        ee = evalerr.report(ref_raw, cand_raw, phases, a.net)
        json.dump(ee, open(os.path.join(d, "evalerr.json"), "w"), indent=1)
        bb = bench(a.sf, a.net, big, small)
        json.dump(bb, open(os.path.join(d, "bench.json"), "w"), indent=1)

        match = None
        if v != "K0" and not a.skip_match:
            mdir = os.path.join(d, "match")
            p = subprocess.run([sys.executable, os.path.join(HERE, "match.py"), "--sf", a.sf,
                                "--fastchess", a.fastchess, "--book", a.book,
                                "--a", f"K0={k0_path}", "--b", f"{v}={path}", "--net", a.net,
                                "--nodes", str(a.nodes), "--pairs", str(a.pairs),
                                "--conc", str(a.conc), "--out", mdir],
                               capture_output=True, text=True)
            match = json.load(open(os.path.join(mdir, "result.json"))) if p.returncode == 0 else {"error": p.stderr[-500:]}
        spec = ({k: list(s) if s else None for k, s in variants.VARIANTS[v].items()} if not pre
                else {"trained": stats.get("train")})
        row = {"net": a.net, "variant": v, "spec": spec,
               "sf_name": stats["sf_name"], "sf_file_bytes": stats["sf_file_bytes"],
               "packed_bytes": stats["packed_bytes"], "packed_xz_bytes": stats["packed_xz_bytes"],
               "tensors": stats["tensors"], "evalerr": ee, "bench": bb,
               "match": {k: match[k] for k in match if k != "cmd"} if match else None,
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(os.path.join(a.work, "results.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        m = row["match"] or {}
        print(f"{a.net} {v}: packed {row['packed_bytes']/1e6:.2f} MB, xz {row['packed_xz_bytes']/1e6:.2f} MB, "
              f"MAE {ee['all']['mae']:.1f}, nps {bb['nps']}, Elo {m.get('elo_b_vs_a')} +/- {m.get('elo_err')}",
              flush=True)


if __name__ == "__main__":
    main()
