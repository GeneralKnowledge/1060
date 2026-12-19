"""Poker workload: batched policy/value inference for many tables at once.

Needs a Poker Evolution Lab checkout (reference forward = poker/agents/neural.py, legal
masks = training/bc.py load_masks, real decisions = results/c0_decisions.npz). Nothing
from the lab is copied here.

Variants
  fp32        one policy, masked softmax over the 6 actions + value.
  fp16        same in half precision (lossy; reported, never a default).
  pop16       16 policies evaluated in one call (population evaluation); decision i is
              played by policy i % 16. Policies are seeded perturbations of the checkpoint.
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import torch

POP = 16
NEAR_TIE = 1e-3


def import_lab(pokerlab: str):
    if pokerlab not in sys.path:
        sys.path.insert(0, pokerlab)
    from poker.agents import neural  # noqa: E402
    from training.bc import load_masks  # noqa: E402
    return neural, load_masks


def softmax_masked(logits, mask):
    z = np.where(mask, logits, -1e9)
    p = np.exp(z - z.max(1, keepdims=True)) * mask
    return p / p.sum(1, keepdims=True)


def synthetic_weights(base: dict, hidden: int, seed: int) -> dict:
    r = np.random.default_rng(seed)
    d, a = base["W1"].shape[0], base["Wp"].shape[1]
    g = lambda *s: (r.standard_normal(s) / np.sqrt(s[0])).astype(np.float32)
    return {"mu": base["mu"], "sd": base["sd"], "W1": g(d, hidden), "b1": np.zeros(hidden, np.float32),
            "W2": g(hidden, hidden), "b2": np.zeros(hidden, np.float32), "Wp": g(hidden, a),
            "bp": np.zeros(a, np.float32), "Wv": g(hidden, 1), "bv": np.zeros(1, np.float32)}


def population(base: dict, seed: int, n: int = POP, scale: float = 0.02) -> list[dict]:
    r = np.random.default_rng(seed)
    pop = []
    for _ in range(n):
        w = {k: v for k, v in base.items() if k != "feature_samples"}
        for k in ("W1", "b1", "W2", "b2", "Wp", "bp", "Wv", "bv"):
            w[k] = (w[k] + scale * r.standard_normal(w[k].shape) * (np.abs(w[k]).mean() + 1e-3)).astype(np.float32)
        pop.append(w)
    return pop


class Policy(torch.nn.Module):
    """P stacked MLPs (P = 1 for a single policy). Decision i uses policy i % P."""

    def __init__(self, ws: list[dict], dtype=torch.float32):
        super().__init__()
        st = lambda k: torch.tensor(np.stack([w[k] for w in ws]), dtype=dtype)
        self.P = len(ws)
        self.dtype = dtype
        self.register_buffer("mu", st("mu").unsqueeze(1))
        self.register_buffer("inv_sd", (1.0 / st("sd").float()).to(dtype).unsqueeze(1))
        for k in ("W1", "W2", "Wp", "Wv"):
            self.register_buffer(k, st(k))
        for k in ("b1", "b2", "bp", "bv"):
            self.register_buffer(k, st(k).unsqueeze(1))
        self.weight_bytes = sum(x.numel() * x.element_size() for x in self.buffers())

    def forward(self, x, mask):
        n = x.shape[0]
        x = x.to(self.dtype)
        # (n, d) -> (P, n/P, d): item i -> policy i % P
        xs = x.view(n // self.P, self.P, -1).transpose(0, 1)
        z = (xs - self.mu) * self.inv_sd
        h = torch.relu(torch.baddbmm(self.b1, z, self.W1))
        h = torch.relu(torch.baddbmm(self.b2, h, self.W2))
        logits = torch.baddbmm(self.bp, h, self.Wp).transpose(0, 1).reshape(n, -1).float()
        v = torch.baddbmm(self.bv, h, self.Wv).transpose(0, 1).reshape(n).float()
        p = torch.softmax(logits.masked_fill(~mask, -1e9), 1)
        return p, v


class PokerPolicy:
    def __init__(self, pokerlab: str, checkpoint: str, hidden: int | None = None, seed: int = 11,
                 variants=("fp32", "fp16", "pop16")):
        self.neural, load_masks = import_lab(pokerlab)
        self.lab = pokerlab
        d = np.load(os.path.join(pokerlab, "results", "c0_decisions.npz"))
        self.X = d["X"].astype(np.float32)
        self.M = load_masks(d)
        self.street = d["street"]
        self.names = list(d["names"])
        ck = self.neural.load(checkpoint)
        self.base = {k: v.astype(np.float32) for k, v in ck.items() if k != "feature_samples"}
        self.feature_samples = int(ck["feature_samples"]) if "feature_samples" in ck else None
        self.checkpoint = os.path.basename(checkpoint)
        from gpulab.repro import file_hash
        self.ck_sha = file_hash(checkpoint)[:12]
        self.seed = seed
        if hidden and hidden != self.base["W1"].shape[1]:
            self.w = synthetic_weights(self.base, hidden, seed)
            self.name = f"poker_policy_synthetic_h{hidden}"
            self.synthetic = True
        else:
            self.w = self.base
            self.name = f"poker_policy_{self.checkpoint.split('.')[0]}"
            self.synthetic = False
        self.pop = population(self.w, seed)
        self.variants = tuple(variants)

    def variants_for(self, dev):
        return tuple(v for v in self.variants if not (v == "fp16" and dev.type == "cpu"))

    def valid_batch(self, variant, b):
        return variant != "pop16" or b % POP == 0

    def host_inputs(self):
        n = (len(self.X) // POP) * POP
        return [self.X[:n], self.M[:n]]

    def build(self, dev, variant):
        if variant == "pop16":
            return Policy(self.pop).to(dev).eval()
        return Policy([self.w], torch.float16 if variant == "fp16" else torch.float32).to(dev).eval()

    def reference(self, inputs):
        """The lab's numpy forward (what NeuralAgent plays with), per policy for pop16."""
        X, M = inputs
        lg, v = self.neural.forward(self.w, X)
        out = [softmax_masked(lg, M).astype(np.float32), v.astype(np.float32)]
        P = np.zeros((len(X), 6), np.float32); V = np.zeros(len(X), np.float32)
        for k, w in enumerate(self.pop):
            idx = np.arange(k, len(X), POP)
            lg, vv = self.neural.forward(w, X[idx])
            P[idx] = softmax_masked(lg, M[idx]); V[idx] = vv
        return out + [P, V]

    def compare(self, variant, out, ref):
        r = ref[2:] if variant == "pop16" else ref[:2]
        p, v = out
        rp, rv = r
        dp, dv = float(np.abs(p - rp).max()), float(np.abs(v - rv).max())
        top = np.sort(rp, 1)
        gap = top[:, -1] - top[:, -2]
        flip = p.argmax(1) != rp.argmax(1)
        near = int((flip & (gap < NEAR_TIE)).sum())
        genuine = int((flip & (gap >= NEAR_TIE)).sum())
        tol_p, tol_v = (5e-3, 5e-2) if variant == "fp16" else (1e-5, 1e-4)
        rec = {"check": f"masked probs + value vs lab numpy forward (tol p {tol_p}, v {tol_v}); "
                        f"argmax flips split near-tie (top-2 gap < {NEAR_TIE}) / genuine",
               "max_abs_prob": dp, "max_abs_value": dv, "argmax_exact": int((~flip).sum()),
               "argmax_near_tie": near, "argmax_genuine": genuine,
               # correctness inputs are a prefix of host_inputs, so the masks line up
               "illegal_mass": float(p[~self.M[:len(p)]].sum())}
        rec["pass"] = dp <= tol_p and dv <= tol_v and genuine == 0 and rec["illegal_mass"] == 0.0
        if variant == "fp16":
            rec["lossy"] = True
        return rec

    def golden(self) -> dict:
        """The lab's stored PC0 outputs for bc.npz reproduce with the lab's forward (sanity
        check that we call the lab code the way the lab does)."""
        ref = os.path.join(self.lab, "compression", "reference", "bc_outputs.npz")
        ck = os.path.join(self.lab, "training", "checkpoints", "bc.npz")
        if not (os.path.exists(ref) and os.path.exists(ck)):
            return {"skipped": "bc.npz or bc_outputs.npz missing"}
        w = self.neural.load(ck)
        lg, v = self.neural.forward(w, self.X)
        g = np.load(ref)
        return {"bc_outputs_max_abs_prob": float(np.abs(softmax_masked(lg, self.M) - g["probs"]).max()),
                "bc_outputs_max_abs_value": float(np.abs(v - g["value"]).max())}

    def equity_context(self, calls: int = 1500, samples: int | None = None) -> dict:
        """CPU cost of the Monte Carlo equity feature per decision (what a table pays before
        the network runs), for scale. Hands are random; streets follow the dataset."""
        from poker.strategy.equity import equity
        samples = samples or self.feature_samples or 48
        rng = random.Random(self.seed)
        deck = [r + s for r in "23456789TJQKA" for s in "cdhs"]
        share = self.X[:, self.names.index("active_share")]
        jobs = []
        for i in range(calls):
            j = rng.randrange(len(self.X))
            nb = [0, 3, 4, 5][int(self.street[j])]
            cards = rng.sample(deck, 2 + nb)
            n_opp = max(1, int(round(share[j] * 6)) - 1)
            jobs.append((cards[:2], cards[2:], n_opp))
        t0 = time.perf_counter()
        for h, b, n in jobs:
            equity(h, b, n, samples, rng)
        us = (time.perf_counter() - t0) / calls * 1e6
        x1 = self.X[:1]
        t0 = time.perf_counter()
        for _ in range(2000):
            self.neural.forward(self.w, x1)
        fwd = (time.perf_counter() - t0) / 2000 * 1e6
        return {"equity_samples": samples, "equity_us_per_decision": round(us, 1),
                "numpy_forward_batch1_us": round(fwd, 1),
                "forward_share_of_decision": round(fwd / (fwd + us), 3)}

    def describe(self):
        return {"checkpoint": self.checkpoint, "checkpoint_sha256_12": self.ck_sha,
                "feature_samples": self.feature_samples, "synthetic": self.synthetic,
                "hidden": int(self.w["W1"].shape[1]), "decisions": len(self.X),
                "population": POP, "population_seed": self.seed}
