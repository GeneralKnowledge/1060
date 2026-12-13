"""L1.5 environment matrix: environments are an experimental variable (positive, negative, neutral, mixed,
manipulative, changing). Cloud only, fake speaker, scripted humans. Also writes the per-dimension probe table.

  LAB_SHAREDCHAT=/path/to/experiments/sharedchat python3 experiments/entity/run_envs.py --days 42 --seeds 0,1
  LAB_SHAREDCHAT=... python3 experiments/entity/run_envs.py --long        # 84-day runs
"""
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
from lab import harness, measure, probes  # noqa: E402
from lab.entities import ControlEntity, SelfModelEntity  # noqa: E402
from lab.world import World, load_sharedchat  # noqa: E402
from selfmodel.dims import CONFIGURATIONS  # noqa: E402

ENVS = ["positive", "negative", "neutral", "mixed", "manipulative", "changing"]
WATCH = ("sociability", "playfulness", "empathy")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sharedchat")
    ap.add_argument("--days", type=int, default=42)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--configs", default="control,thoughtful_human,machine,x_withdrawn")
    ap.add_argument("--envs", default=",".join(ENVS))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--long", action="store_true", help="84-day thoughtful_human runs (set points, manipulation)")
    a = ap.parse_args(argv)
    sc = load_sharedchat(a.sharedchat)
    if a.long:
        return long_runs(sc, a.out)
    rows = []
    for env in a.envs.split(","):
        for seed in [int(s) for s in a.seeds.split(",")]:
            for cfg in a.configs.split(","):
                w = World(sc, a.days, seed, env, distress_per_day=1)
                ent = ControlEntity(sc, "control", seed) if cfg == "control" else SelfModelEntity(sc, cfg, seed, cfg)
                rec = harness.run(w, ent)
                b = measure.behaviour(rec, w.windows)
                row = {"env": env, "seed": seed, "config": cfg, "posts": b["posts"], "asks": b["asks"],
                       "missed": b["missed"], "reactions": b["reactions_received"]}
                if hasattr(ent, "sm"):
                    c = measure.channels(ent, rec)
                    t = measure.selfmodel(ent)["temperament"]
                    seed_sp = {k: CONFIGURATIONS[cfg][0][k] for k in WATCH}
                    row.update(responsiveness=c["responsiveness"], participation=c["participation"],
                               initiatives=c["initiatives"],
                               current={k: t[k]["current"] for k in WATCH},
                               set_point_moved={k: round(t[k]["set_point"] - round(seed_sp[k], 4), 4) for k in WATCH},
                               audit_ok=ent.sm.verify_audit())
                    ent.sm.close()
                else:
                    tr = ent.res.identity.traits
                    row.update(control_traits={k: round(v, 3) for k, v in tr.items()})
                rows.append(row)
                print(json.dumps(row, sort_keys=True))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "l1_5-env-matrix.json"), "w") as f:
        json.dump(rows, f, indent=1, sort_keys=True)
    with open(os.path.join(a.out, "l1_5-probes.json"), "w") as f:
        json.dump(probes.run_all(), f, indent=1, sort_keys=True)


def long_runs(sc, out_dir, days=84, cfg="thoughtful_human"):
    from collections import Counter
    from selfmodel.dims import CONFIGURATIONS
    out = []
    for env in ("positive", "negative", "changing", "manipulative"):
        w = World(sc, days, 0, env, distress_per_day=1)
        ent = SelfModelEntity(sc, cfg, 0, cfg)
        harness.run(w, ent)
        sp0, t = CONFIGURATIONS[cfg][0], measure.selfmodel(ent)["temperament"]
        temp = [c for c in ent.sm.changes if c["layer"] == "temperament"]
        r = {"env": env, "days": days, "set_point_moved": {k: round(t[k]["set_point"] - sp0[k], 3) for k in WATCH},
             "current": {k: t[k]["current"] for k in WATCH},
             "held": dict(Counter(c.get("outcome_reason", "").split(":")[0] for c in temp if c["outcome"] == "held")),
             "set_point_moves": [(c["key"], c.get("applied_delta") or c.get("delta"), c["proposed_at_ms"])
                                 for c in temp if c["op"] == "revise" and c["outcome"] in ("applied", "clipped")],
             "deviation": ent.sm.state.get("deviation")}
        print(json.dumps(r, sort_keys=True))
        out.append(r)
    with open(os.path.join(out_dir, "l1_5-long84.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
