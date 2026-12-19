"""Replay every tournament in one or more history files with sng.replay.check_history (no agents).

    python research/sng_check_histories.py /tmp/sng_histories/*.jsonl.gz
"""
import gzip
import json
import multiprocessing as mp
import sys

sys.path.insert(0, ".")
from sng.replay import check_history  # noqa: E402


def check(line):
    h = json.loads(line)
    return h["digest"], check_history(h), h["n_hands"]


def main(paths):
    out = {}
    with mp.get_context("fork").Pool(4) as pool:
        for p in paths:
            with gzip.open(p, "rt") as f:
                res = pool.map(check, f, chunksize=20)
            bad = [(d, pr) for d, pr, _ in res if pr]
            out[p.rsplit("/", 1)[-1]] = {"tournaments": len(res), "hands": sum(n for *_, n in res),
                                         "with_problems": len(bad), "first_problems": bad[:3]}
            print(p, out[p.rsplit("/", 1)[-1]], flush=True)
    return out


if __name__ == "__main__":
    r = main(sys.argv[1:])
    json.dump(r, open("results/sng/history_replay_check.json", "w"), indent=1)
