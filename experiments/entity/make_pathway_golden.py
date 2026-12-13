"""Golden decisions for the resident integration contract (pathway/0.1): three profiles (all dimensions 0.15, all
0.5, all 0.85) through the same 7-day script. Any implementation of the pathways (a resident, a Rust port) must
reproduce these records exactly. Regenerate only when a pathway changes on purpose, and say so in the PR.
Run: python3 experiments/entity/make_pathway_golden.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lab.pathway_world import ReferenceAgent, script  # noqa: E402
from lab.probes import dims_with  # noqa: E402

PROFILES = {"low": 0.15, "mid": 0.5, "high": 0.85}
PATH = os.path.join(HERE, "fixtures", "pathways", "golden.json")


def build():
    steps = script(7, 0)
    out = {}
    for name, v in PROFILES.items():
        a = ReferenceAgent(dims_with(base=v), "golden_" + name).run(steps)
        out[name] = {"dims": a.dims, "records": a.log}
        a.sm.close()
    return out


if __name__ == "__main__":
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w") as f:
        json.dump(build(), f, indent=0, sort_keys=True)
    print(PATH)
