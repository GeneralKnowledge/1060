"""Re-export a trained student (student.pt + train.json) through the exact container path.
python3 e1b/reexport.py DIR"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import mixed, pack, sf18  # noqa: E402
from e1b.train import Student  # noqa: E402

d = sys.argv[1]
a = json.load(open(os.path.join(d, "train.json")))["args"]
base = sf18.load(a["net"])
tiers = tier_of_row = None
if a.get("tiers"):
    tiers = [(float(x.split(":")[0]), x.split(":")[1]) for x in a["tiers"].split(",")]
    tier_of_row = mixed.assign_tiers(np.load(a["usage"]).astype(np.float64), tiers)
m = Student(base.t, a["scheme"], a["group"], tiers=tiers, tier_of_row=tier_of_row)
m.psqt8 = a.get("psqt8", False)
m.load_state_dict(torch.load(os.path.join(d, "student.pt")))
net, entries = m.export(base)
blob = pack.pack(entries)
open(os.path.join(d, "net.nqc"), "wb").write(blob)
name = sf18.save(net, os.path.join(d, "net.nnue"))
tj = json.load(open(os.path.join(d, "train.json")))
tj.update(sf_name=name, **pack.size_report(entries))
json.dump(tj, open(os.path.join(d, "train.json"), "w"), indent=1)
print(d, name, tj["packed_xz_bytes"])
