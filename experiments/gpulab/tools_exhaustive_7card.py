"""Exhaustive check: hand_key vs phevaluator on all 133,784,560 seven-card hands (CPU, ~10 min).

python3 tools_exhaustive_7card.py POKERLAB [--out results/hand_eval_exhaustive.json]
Every hand's (key, phevaluator rank) pair must define one bijection between the 4,824 distinct
classes that is order-reversing. Checked chunk by chunk against a growing key->rank table.
"""
import itertools, json, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0] or ".")
import numpy as np, torch
from phevaluator.evaluator import _EVALUATORS
from workloads.poker_hands import hand_key

ev7 = _EVALUATORS[7]
table = {}
t0 = time.time(); n = 0; bad = 0
for a, b in itertools.combinations(range(52), 2):
    if b != a + 1 and False:
        pass
    rest = np.array(list(itertools.combinations(range(b + 1, 52), 5)), np.int64)
    if len(rest) == 0:
        continue
    h = np.concatenate([np.full((len(rest), 1), a), np.full((len(rest), 1), b), rest], 1)
    k = hand_key(torch.from_numpy(h)).numpy()
    r = np.fromiter((ev7(*map(int, x)) for x in h), np.int64, len(h))
    for kk, rr in set(zip(k.tolist(), r.tolist())):
        if table.setdefault(kk, rr) != rr:
            bad += 1
    n += len(h)
ks = sorted(table); rs = [table[x] for x in ks]
order_ok = all(rs[i] > rs[i + 1] for i in range(len(rs) - 1))
bij = len(set(rs)) == len(rs)
res = {"hands": n, "distinct_keys": len(ks), "distinct_ranks": len(set(rs)), "key_rank_conflicts": bad,
       "order_reversing": order_ok, "bijection": bij, "pass": bad == 0 and order_ok and bij,
       "seconds": round(time.time() - t0)}
print(json.dumps(res))
if len(sys.argv) > 2:
    json.dump(res, open(sys.argv[2], "w"), indent=1)
