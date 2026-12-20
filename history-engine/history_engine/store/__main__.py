"""python -m history_engine.store w1 [--seeds 1 2 3] [--out build/store-w1]"""

import argparse
import json

from . import w1

ap = argparse.ArgumentParser(prog="python -m history_engine.store")
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("w1", help="the first store experiment on the village (about 5 minutes for 3 seeds)")
p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
p.add_argument("--out", default="build/store-w1")
a = ap.parse_args()
if a.cmd == "w1":
    print(json.dumps(w1.main(a.seeds, a.out), indent=1, default=str))
