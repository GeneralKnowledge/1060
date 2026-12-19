"""Behaviour cloning: initialise the policy from E1-A's recorded decisions (C0 data, dev tables only).

The legal mask for each decision is rebuilt from the stored exact state (layer 1).

    python -m training.bc results/c0_decisions.npz training/checkpoints/bc.npz
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from poker.agents.neural import legal_mask
from poker.representation import exact

from .policy import PolicyNet


def targets(d):
    a, frac = d["action"], d["raise_frac"]
    y = np.where(a == 0, 0, 1).astype(np.int64)
    r = a == 3
    y[r] = np.select([frac[r] < 0.75, frac[r] < 1.5, frac[r] < 3.0], [2, 3, 4], 5)
    return y


def load_masks(d):
    buf, lens = d["exact"].tobytes(), d["exact_len"]
    offs = np.concatenate([[0], np.cumsum(lens)])
    return np.stack([legal_mask(exact.decode(buf[offs[i]:offs[i + 1]])) for i in range(len(lens))])


def train(path, out, epochs=30, device="cpu", seed=0):
    torch.manual_seed(seed)
    d = np.load(path)
    X = d["X"].astype(np.float32)
    y = targets(d)
    M = load_masks(d)
    y = np.where(M[np.arange(len(y)), y], y, np.where(M[:, 5] & (y >= 2), 5, 1))  # snap to a legal action
    sess = np.array([f"{t}:{s}" for t, s in zip(d["table"], d["session"])])
    uniq = sorted(set(sess))
    te = np.isin(sess, [uniq[i] for i in range(0, len(uniq), 4)])
    net = PolicyNet().to(device)
    # c0_decisions.npz files written before the key existed were recorded at 100 samples
    net.feature_samples.fill_(int(d["feature_samples"]) if "feature_samples" in d.files else 100)
    net.mu.copy_(torch.tensor(X[~te].mean(0)))
    net.sd.copy_(torch.tensor(X[~te].std(0) + 1e-6))
    Xt, Mt, yt = (torch.tensor(v, device=device) for v in (X, M, y))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    tr_idx = np.where(~te)[0]
    for ep in range(epochs):
        perm = np.random.default_rng(ep).permutation(tr_idx)
        for s in range(0, len(perm), 512):
            b = torch.tensor(perm[s:s + 512], device=device)
            logits, _ = net(Xt[b], Mt[b])
            loss = torch.nn.functional.cross_entropy(logits, yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits, _ = net(Xt, Mt)
        pred = logits.argmax(1).cpu().numpy()
    acc_te = float((pred[te] == y[te]).mean())
    net.save_npz(out)
    torch.save(net.state_dict(), out.replace(".npz", ".pt"))
    print(f"behaviour cloning: test accuracy {acc_te:.3f} on {te.sum()} held-back decisions -> {out}")
    return net, acc_te


if __name__ == "__main__":
    train(sys.argv[1], sys.argv[2])
