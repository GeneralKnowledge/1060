"""L2 D1 summary: low / high sociability / thoughtful_human / control on the resident's day baseline, 28 days x 3
seeds, distress lines; writes results/l2_d1-summary.json. Cloud only, fake speaker.
  LAB_SHAREDCHAT=<7gt8wp at c19ce09+>/experiments/sharedchat python3 experiments/entity/run_d1.py"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("PYTHONHASHSEED") != "0":           # replay across processes (see run_lab.py)
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
from test_behaviour import _cfg, lab_run, LO, HI  # noqa: E402
from lab import harness, measure  # noqa: E402
from lab.entities import ControlEntity  # noqa: E402
from lab.world import World, load_sharedchat  # noqa: E402


def main():
    sc = load_sharedchat()
    out = {}
    for name, c in (("low", _cfg("_lo", sociability=LO)), ("high", _cfg("_hi", sociability=HI)),
                    ("thoughtful_human", "thoughtful_human")):
        agg, states, tones = Counter(), Counter(), Counter()
        for s in (0, 1, 2):
            ent, rec, m = lab_run(c, 28, s, distress=2)
            for k in ("direct_decided", "participation", "initiatives"):
                agg[k] += m[k]
            agg["resp_x"] += m["responsiveness"] * m["direct_decided"]
            for k in ("held", "held_answered_on_wake", "held_dropped"):
                agg[k] += ent.res.counts[k]
            for d in rec["decisions"]:
                if d["outcome"] == "posted":
                    states[d.get("state")] += 1
            tones.update(m["tones"])
            b = measure.behaviour(rec, World(sc, 28, s, "default", distress_per_day=2).windows)
            agg["asks"] += b["asks"]
            agg["missed"] += b["missed"]
        agg["responsiveness"] = round(agg.pop("resp_x") / agg["direct_decided"], 3)
        out[name] = {"totals": dict(agg), "posts_by_state": dict(states), "tones": dict(tones)}
        print(name, json.dumps(out[name]))
    ag = Counter()
    for s in (0, 1, 2):
        w = World(sc, 28, s, "default", distress_per_day=2)
        ent = ControlEntity(sc, "control", s)
        rec = harness.run(w, ent)
        b = measure.behaviour(rec, w.windows)
        for k in ("asks", "missed", "posts"):
            ag[k] += b[k]
        for k in ("held", "held_answered_on_wake", "held_dropped"):
            ag[k] += ent.res.counts[k]
    out["control"] = dict(ag)
    print("control", dict(ag))
    with open(os.path.join(HERE, "results", "l2_d1-summary.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
