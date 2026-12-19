"""PC0: freeze the FP32 reference models, export them as PCM1, and record reference size, speed and
reference outputs (for PC1+ policy divergence). Strength comes from the paired tournament results."""
from __future__ import annotations

import hashlib
import json
import lzma
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compression import pcm  # noqa: E402
from poker.agents.neural import forward  # noqa: E402
from training.bc import load_masks, targets  # noqa: E402

MODELS = {
    "bc": ("training/checkpoints/bc.npz", "BC imitation of E1-A (test acc 0.918)",
           "results/m5_ppo_cloud.md (BC rows)"),
    "ppo_cloud_it115": ("training/checkpoints/ppo_cloud_it115.npz",
                        "first PPO run, final checkpoint; OVERFITTED (dev +190, held-out negative)",
                        "results/m5_ppo_cloud_confirm.json, results/m5_ppo_cloud_heldout.json"),
}


def softmax_masked(logits, mask):
    z = np.where(mask, logits, -1e9)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z) * mask
    return p / p.sum(1, keepdims=True)


def timeit(fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def main():
    os.makedirs("compression/reference", exist_ok=True)
    d = np.load("results/c0_decisions.npz")
    X, M = d["X"], load_masks(d)
    y = targets(d)
    y = np.where(M[np.arange(len(y)), y], y, np.where(M[:, 5] & (y >= 2), 5, 1))  # same labels as BC
    report = {}
    for name, (src, desc, strength) in MODELS.items():
        w = {k: v.astype(np.float32) for k, v in np.load(src).items()}
        params = int(sum(v.size for k, v in w.items() if k not in ("mu", "sd")))
        path = f"compression/reference/{name}.pcm"
        pcm.save(path, w, {"arch": "mlp 34-128-128 -> pi6, v1 (relu)", "name": name, "description": desc,
                           "source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(),
                           "features": "poker.representation.features.NAMES (34)",
                           "actions": "fold, check_call, bet_half, bet_pot, bet_2pot, all_in"})
        w2, _ = pcm.load(path)
        assert all(np.array_equal(w[k], w2[k]) for k in w), "PCM1 round trip not exact"
        blob = open(path, "rb").read()
        logits, v = forward(w2, X)
        P = softmax_masked(logits, M)
        np.savez_compressed(f"compression/reference/{name}_outputs.npz", probs=P.astype(np.float32),
                            value=v.astype(np.float32))
        one = X[:1]
        batch = X[:256]
        report[name] = {
            "description": desc, "strength_evidence": strength, "params": params,
            "fp32_weight_bytes": params * 4, "pcm1_bytes": len(blob), "pcm1_xz_bytes": len(lzma.compress(blob, preset=9)),
            "latency_us_batch1_numpy": round(timeit(lambda: forward(w2, one), 2000) * 1e6, 1),
            "latency_us_per_decision_batch256_numpy": round(timeit(lambda: forward(w2, batch), 200) / 256 * 1e6, 2),
            "reference_greedy_action_mix": np.bincount(P.argmax(1), minlength=6).tolist(),
            "agreement_with_e1a_actions": round(float((P.argmax(1) == y).mean()), 4),
        }
    # Feature computation (MC equity) is the real per-decision cost at the table; measure it once.
    report["note"] = ("Network forward is microseconds; a decision at the table is dominated by feature "
                      "computation (48-sample MC equity) and PokerKit, so compression gains here are storage "
                      "and multi-agent residency first, speed second.")
    json.dump(report, open("results/pc0_baseline.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
