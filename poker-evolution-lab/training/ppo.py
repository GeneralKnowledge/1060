"""M5: PPO for the neural poker policy. CPU actors run PokerKit tables; one learner (GPU if present).

Training streams (development opponents only; the held-out benchmark is never touched):
  self-play   a second seat plays the current policy (its decisions are also learned from)
  historical  saved checkpoints of earlier policies
  fixtures    the five E1 opponents, E1-A and the six starting styles (incl. the Aggressive challenge)

Each iteration: actors play `decks` decks x 6 seat rotations each, return trajectories; the
learner runs PPO on them and broadcasts new weights. Runs stop after --minutes and can resume,
so laptop runs fit in hour-long chunks.

    python -m training.ppo --init training/checkpoints/bc.pt --minutes 55 --device cuda --workers 7
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np

FIXTURES = ["random", "station", "tight", "aggressive", "balanced", "mathematical", "style:tight",
            "style:aggressive", "style:mathematical", "style:bluffer", "style:positional", "style:adaptive"]


def _actor(args):
    weights, seed, decks, history = args
    from poker.agents.neural import NeuralAgent, load
    from poker.environment.game import play_hand
    from tournaments.opponents import make
    from tournaments.runner import deck_for
    from tournaments.seating import rotations

    rng = random.Random(seed)
    learner = NeuralAgent(seed, weights, record=True)
    if rng.random() < 0.5:
        second = NeuralAgent(seed + 1, weights, record=True)  # self-play stream
    elif history and rng.random() < 0.6:
        second = NeuralAgent(seed + 1, load(rng.choice(history)))  # historical stream
    else:
        second = make(rng.choice(FIXTURES), seed + 1)
    others = [make(rng.choice(FIXTURES), seed + 2 + i) for i in range(4)]
    agents = [learner, second] + others
    names = [f"P{i + 1}" for i in range(6)]
    t0 = time.time()
    chips = 0
    hands = 0
    for k in range(decks):
        deck = deck_for(seed, k)
        for i, ag in enumerate(agents):
            ag.rng.seed(seed * 1_000_003 + k * 31 + i)
        for rot in rotations(6):
            rec = play_hand([agents[a] for a in rot], deck, players=[names[a] for a in rot])
            chips += rec.payoffs[rot.index(0)]
            hands += 1
    buf = learner.buffer + (second.buffer if isinstance(second, NeuralAgent) and second.record else [])
    X = np.stack([b[0] for b in buf]).astype(np.float32)
    M = np.stack([b[1] for b in buf])
    A = np.array([b[2] for b in buf], dtype=np.int64)
    LP = np.array([b[3] for b in buf], dtype=np.float32)
    V = np.array([b[4] for b in buf], dtype=np.float32)
    R = np.array([b[5] for b in buf], dtype=np.float32)
    return X, M, A, LP, V, R, {"hands": hands, "chips_bb": chips / 100, "secs": time.time() - t0}


def ppo_update(net, opt, data, device, epochs=4, mb=2048, clip=0.2, vcoef=0.5, ent=0.01, rscale=20.0):
    import torch
    X, M, A, LP, V, R = (torch.tensor(v, device=device) for v in data)
    Rs = torch.clamp(R / rscale, -5, 5)
    adv = Rs - V
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(X)
    stats = []
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, mb):
            b = perm[s:s + mb]
            logits, v = net(X[b], M[b])
            logp_all = torch.log_softmax(logits, -1)
            lp = logp_all.gather(1, A[b][:, None]).squeeze(1)
            ratio = torch.exp(lp - LP[b])
            pg = -torch.min(ratio * adv[b], torch.clamp(ratio, 1 - clip, 1 + clip) * adv[b]).mean()
            vl = ((v - Rs[b]) ** 2).mean()
            p = logp_all.exp()
            entropy = -(p * torch.where(M[b], logp_all, torch.zeros_like(logp_all))).sum(-1).mean()
            loss = pg + vcoef * vl - ent * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            stats.append((pg.item(), vl.item(), entropy.item()))
    return np.mean(stats, 0).tolist()


def dev_eval(pool, path, decks, seed, workers):
    """Paired against E1-A at the E1 development table, on monitor-range seeds (progress only, never a
    gate or a selection rule). Uses the actor pool,
    which was forked before CUDA started."""
    from poker.evaluation.metrics import mean_ci
    from tournaments.runner import TableConfig, _work
    opps = ["random", "station", "tight", "aggressive", "balanced"]
    cfg = TableConfig()
    chunk = max(1, decks // workers)

    def slot0(lineup):
        jobs = [(lineup, seed, s, min(decks, s + chunk), cfg, False) for s in range(0, decks, chunk)]
        blocks = []
        for _, _, _, adj in sorted(pool.map(_work, jobs), key=lambda o: o[0]):
            blocks += adj[0]
        return [v / 6 / cfg.bb * 100 for v in blocks]

    a = slot0([f"neural:{path}"] + opps)
    b = slot0(["mathematical"] + opps)
    m, _, _ = mean_ci(a)
    dm, lo, hi = mean_ci([x - y for x, y in zip(a, b)])
    return {"bb100_adj": round(m, 1), "diff_vs_e1a": round(dm, 1), "diff_ci95": [round(lo, 1), round(hi, 1)],
            "seed": seed, "hands": decks * 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="training/checkpoints/bc.pt")
    ap.add_argument("--run", default="training/runs/ppo1")
    ap.add_argument("--minutes", type=float, default=55)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--decks", type=int, default=8, help="decks per actor per iteration (x6 hands)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--feature-samples", type=int, default=0, help="only for an --init without the value")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-decks", type=int, default=400)
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    pool = mp.get_context("fork").Pool(a.workers)  # before CUDA is initialised
    import torch
    from .policy import PolicyNet

    device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    net = PolicyNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    state_path = run / "state.pt"
    it, hands_total, history = 0, 0, []
    if state_path.exists():
        st = torch.load(state_path, map_location=device)
        net.load_legacy(st["net"])
        opt.load_state_dict(st["opt"])
        it, hands_total, history = st["it"], st["hands"], st["history"]
        print(f"resumed at iteration {it}, {hands_total} hands")
    else:
        net.load_legacy(torch.load(a.init, map_location=device))
        if a.feature_samples:
            if int(net.feature_samples) not in (0, a.feature_samples):
                raise SystemExit(f"--init was trained with {int(net.feature_samples)} samples")
            net.feature_samples.fill_(a.feature_samples)
        if not int(net.feature_samples):
            raise SystemExit("--init has no feature_samples; pass --feature-samples")
    log = open(run / "log.jsonl", "a")
    meta = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "workers": a.workers, "decks": a.decks, "torch": torch.__version__}
    print(json.dumps(meta), flush=True)
    t_end = time.time() + a.minutes * 60
    while time.time() < t_end:
        it += 1
        w = net.export()
        t0 = time.time()
        jobs = [(w, 1_000_000 + it * 1000 + j, a.decks, history) for j in range(a.workers)]
        outs = pool.map(_actor, jobs)
        t_act = time.time() - t0
        data = [np.concatenate([o[i] for o in outs]) for i in range(6)]
        hands = sum(o[6]["hands"] for o in outs)
        chips = sum(o[6]["chips_bb"] for o in outs)
        hands_total += hands
        t1 = time.time()
        pg, vl, ent = ppo_update(net, opt, data, device)
        if device == "cuda":
            torch.cuda.synchronize()
        t_learn = time.time() - t1
        row = {"it": it, "hands": hands_total, "decisions": int(len(data[0])), "actor_s": round(t_act, 2),
               "learner_s": round(t_learn, 3), "hands_per_s": round(hands / (t_act + t_learn), 1),
               "train_bb100": round(chips / hands * 100, 1), "pg": round(pg, 4), "vloss": round(vl, 4),
               "entropy": round(ent, 3)}
        if it % a.eval_every == 0:
            ck = str(run / f"it{it:05d}.npz")
            net.save_npz(ck)
            history = (history + [ck])[-12:]
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it, "hands": hands_total,
                        "history": history}, state_path)
            row["eval"] = dev_eval(pool, ck, a.eval_decks, 3000 + it, a.workers)  # monitor range (experience/seeds.py)
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
    net.save_npz(str(run / "last.npz"))
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it, "hands": hands_total,
                "history": history}, state_path)
    pool.close()


if __name__ == "__main__":
    main()
