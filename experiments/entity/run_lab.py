"""Entity Evolution Lab L1 runner: cloud only, fake speaker only, scripted humans only.

  LAB_SHAREDCHAT=/path/to/experiments/sharedchat python3 experiments/entity/run_lab.py --days 7 --seeds 0,1 \\
      --configs control,thoughtful_human,inventor,x_withdrawn --stream default --out runs/l1

There is deliberately no real-model option in L1 (no network, no laptop). L3 adds one, after review."""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# The resident (PR 37) iterates sets in places (e.g. topic ties), so its output depends on Python's string hash seed.
# Pin it, so a run replays across processes, not only within one.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
sys.path.insert(0, HERE)
from lab import harness, measure  # noqa: E402
from lab.entities import ControlEntity, SelfModelEntity  # noqa: E402
from lab.world import PHASES, STREAMS, World, load_sharedchat  # noqa: E402
from selfmodel.dims import CONFIGURATIONS  # noqa: E402


def make(sc, cfg, seed, out):
    if cfg == "control":
        return ControlEntity(sc, "control", seed)
    path = os.path.join(out, "selfmodel.sqlite") if out else None
    return SelfModelEntity(sc, cfg, seed, cfg, path=path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sharedchat")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--configs", default="control,thoughtful_human,inventor,philosopher,journalist,machine,emergent")
    ap.add_argument("--stream", default="default", choices=sorted(STREAMS) + sorted(PHASES))
    ap.add_argument("--distress", type=int, default=0, help="distress lines per day (tone tests)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    sc = load_sharedchat(a.sharedchat)
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        world = World(sc, a.days, seed, a.stream, distress_per_day=a.distress)
        for cfg in a.configs.split(","):
            if cfg != "control" and cfg not in CONFIGURATIONS:
                sys.exit(f"unknown configuration {cfg}")
            out = os.path.join(a.out, f"seed{seed}", cfg) if a.out else None
            if out:
                os.makedirs(out, exist_ok=True)
            ent = make(sc, cfg, seed, out)
            rec = harness.run(world, ent, out)
            row = {"seed": seed, "config": cfg, **measure.behaviour(rec, world.windows),
                   "selfmodel": measure.selfmodel(ent),
                   "channels": measure.channels(ent, rec) if hasattr(ent, "sm") else None, "fingerprint": harness.fingerprint(rec)[:16]}
            rows.append(row)
            print(f"seed {seed} {cfg:<17} posts {row['posts']:>3} ({row['posts_per_100']}/100) "
                  f"init {row['initiatives']} interrupt {row['interruptions']} missed {row['missed']}/{row['asks']} "
                  + (f"| SM {row['selfmodel']['outcomes']} active interests "
                     f"{[k for k, v in row['selfmodel']['interests'].items() if v['status'] == 'active']}"
                     if row["selfmodel"] else ""))
    if a.out:
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(rows, f, indent=1, sort_keys=True)
    return rows


if __name__ == "__main__":
    main()
