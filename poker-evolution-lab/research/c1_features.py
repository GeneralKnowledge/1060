"""C1: feature activity, decision sensitivity and precision loss, per stratum.

A small MLP (numpy) is trained to imitate E1-A's decisions from the layer-2 features
(train/test split by whole session, never by decision). Then for every feature:
  activity     share of decisions where it differs from its most common value
  sensitivity  share of held-out decisions whose predicted action changes when the
               feature is shuffled (permutation), overall and per stratum
  precision    share of decisions that change when only this feature is quantised to
               8, 4 or 2 bits (uniform over its observed range)
The surrogate is only a probe: sensitivities describe what the surrogate relies on,
which approximates, not equals, what E1-A relies on (its accuracy is reported).

    python -m research.c1_features results/c0_decisions.npz results/c1_features
"""
from __future__ import annotations

import json
import sys

import numpy as np

STREETS = ["preflop", "flop", "turn", "river"]
SPR = ["spr<1", "spr1-3", "spr3-8", "spr>8"]
ACTIONS = ["fold", "check", "call", "raise"]


class MLP:
    def __init__(self, d, h, k, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 1 / np.sqrt(d), (d, h)).astype(np.float32)
        self.b1 = np.zeros(h, np.float32)
        self.W2 = r.normal(0, 1 / np.sqrt(h), (h, k)).astype(np.float32)
        self.b2 = np.zeros(k, np.float32)

    def forward(self, X):
        H = np.maximum(0, X @ self.W1 + self.b1)
        Z = H @ self.W2 + self.b2
        return H, Z

    def predict(self, X):
        return self.forward(X)[1].argmax(1)

    def fit(self, X, y, epochs=40, lr=2e-3, bs=256, seed=0):
        r = np.random.default_rng(seed)
        ps = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in ps]
        v = [np.zeros_like(p) for p in ps]
        t = 0
        for _ in range(epochs):
            idx = r.permutation(len(X))
            for s in range(0, len(X), bs):
                b = idx[s:s + bs]
                H, Z = self.forward(X[b])
                Z = Z - Z.max(1, keepdims=True)
                P = np.exp(Z)
                P /= P.sum(1, keepdims=True)
                P[np.arange(len(b)), y[b]] -= 1
                G = P / len(b)
                gW2 = H.T @ G
                gb2 = G.sum(0)
                GH = (G @ self.W2.T) * (H > 0)
                gW1 = X[b].T @ GH
                gb1 = GH.sum(0)
                t += 1
                for i, g in enumerate([gW1, gb1, gW2, gb2]):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    ps[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)


def quantise(col, bits, lo, hi):
    if hi <= lo:
        return col
    levels = 2 ** bits - 1
    return lo + np.round((col - lo) / (hi - lo) * levels) / levels * (hi - lo)


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(path, out):
    d = np.load(path, allow_pickle=False)
    X, y = d["X"].astype(np.float32), d["action"].astype(np.int64)
    names = [str(n) for n in d["names"]]
    sess = np.array([f"{t}:{s}" for t, s in zip(d["table"], d["session"])])
    uniq = sorted(set(sess))
    test_sessions = set(uniq[i] for i in range(0, len(uniq), 4))  # every 4th whole session
    te = np.array([s in test_sessions for s in sess])
    tr = ~te
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    net = MLP(X.shape[1], 64, 4)
    net.fit(Z[tr], y[tr])
    base = net.predict(Z[te])
    acc_tr = float((net.predict(Z[tr]) == y[tr]).mean())
    acc_te = float((base == y[te]).mean())
    majority = float((y[te] == np.bincount(y[tr]).argmax()).mean())
    Xte = X[te]
    # Strata are recomputed from the exact layer (layer 1), so a tag definition can change without
    # re-running any poker: this is what keeping the lossless state buys.
    from poker.representation import exact
    from poker.representation.features import strata as tag
    buf, lens = d["exact"].tobytes(), d["exact_len"]
    offs = np.concatenate([[0], np.cumsum(lens)])
    large = np.array([tag(exact.decode(buf[offs[i]:offs[i + 1]]))["allin_or_large"] for i in range(len(lens))])
    rng = np.random.default_rng(1)
    strata = {
        **{f"street={STREETS[k]}": d["street"][te] == k for k in range(4)},
        **{f"{SPR[k]}": d["spr_band"][te] == k for k in range(4)},
        "heads-up": ~d["multiway"][te], "multiway": d["multiway"][te],
        "all-in or large bet": large[te],
    }
    for s in sorted(set(d["aggressor"][te])):
        strata[f"aggressor={s}"] = d["aggressor"][te] == s
    rows = []
    lo, hi = X[tr].min(0), X[tr].max(0)
    for j, name in enumerate(names):
        col = X[:, j]
        vals, counts = np.unique(np.round(col, 3), return_counts=True)
        mode = vals[counts.argmax()]
        activity = float((np.round(col, 3) != mode).mean())
        Zp = Z[te].copy()
        Zp[:, j] = rng.permutation(Zp[:, j])
        flip = net.predict(Zp) != base
        per = {k: float(flip[m].mean()) for k, m in strata.items() if m.sum() >= 50}
        prec = {}
        for bits in (8, 4, 2):
            Xq = Xte.copy()
            Xq[:, j] = quantise(Xq[:, j], bits, lo[j], hi[j])
            prec[bits] = float((net.predict((Xq - mu) / sd) != base).mean())
        rows.append({"feature": name, "activity": activity, "sensitivity": float(flip.mean()),
                     "max_stratum_sensitivity": max(per.values()) if per else 0.0,
                     "max_stratum": max(per, key=per.get) if per else "", "per_stratum": per,
                     "flip_8bit": prec[8], "flip_4bit": prec[4], "flip_2bit": prec[2]})
    allq = {}
    for bits in (8, 6, 4, 3, 2):
        Xq = np.stack([quantise(Xte[:, j], bits, lo[j], hi[j]) for j in range(X.shape[1])], 1)
        allq[bits] = float((net.predict((Xq - mu) / sd) != base).mean())
    act = np.array([r["activity"] for r in rows])
    sen = np.array([r["sensitivity"] for r in rows])
    mx = np.array([r["max_stratum_sensitivity"] for r in rows])
    res = {
        "decisions": int(len(y)), "train": int(tr.sum()), "test": int(te.sum()),
        "test_sessions": sorted(test_sessions),
        "action_share": {a: float((y == i).mean()) for i, a in enumerate(ACTIONS)},
        "surrogate": {"train_acc": acc_tr, "test_acc": acc_te, "majority_baseline": majority},
        "strata_sizes": {k: int(m.sum()) for k, m in strata.items()},
        "spearman_activity_vs_sensitivity": spearman(act, sen),
        "spearman_activity_vs_max_stratum": spearman(act, mx),
        "all_features_quantised_flip": allq,
        "exact_bytes_per_decision": float(d["exact_len"].mean()),
        "features": sorted(rows, key=lambda r: -r["sensitivity"]),
    }
    with open(out + ".json", "w") as f:
        json.dump(res, f, indent=2)
    L = ["# C1 feature analysis (E1-A decisions, development tables only)\n",
         f"{res['decisions']} decisions ({res['train']} train / {res['test']} test, split by whole session). "
         f"Surrogate MLP imitating E1-A: test accuracy {acc_te:.3f} (train {acc_tr:.3f}; majority-class "
         f"baseline {majority:.3f}). Sensitivity = share of test decisions whose predicted action changes "
         f"when the feature is shuffled.\n",
         f"Activity vs sensitivity rank correlation: {res['spearman_activity_vs_sensitivity']:+.2f} overall, "
         f"{res['spearman_activity_vs_max_stratum']:+.2f} against the most sensitive stratum.\n",
         "| Feature | Activity | Sensitivity | Most sensitive stratum | there | flips at 8 / 4 / 2 bits |",
         "|---|---|---|---|---|---|"]
    for r in res["features"]:
        L.append(f"| {r['feature']} | {r['activity']:.2f} | {r['sensitivity']:.3f} | {r['max_stratum']} | "
                 f"{r['max_stratum_sensitivity']:.3f} | {r['flip_8bit']:.3f} / {r['flip_4bit']:.3f} / "
                 f"{r['flip_2bit']:.3f} |")
    L.append("\nAll features quantised together, share of decisions that change: " +
             ", ".join(f"{b} bits {v:.3f}" for b, v in allq.items()))
    L.append(f"\nStorage: exact layer {res['exact_bytes_per_decision']:.0f} bytes/decision; "
             f"features {X.shape[1]} x 4 = {4 * X.shape[1]} bytes as float32.")
    L.append("\nStrata sizes (test): " + ", ".join(f"{k} {v}" for k, v in res["strata_sizes"].items()))
    with open(out + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:4]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
