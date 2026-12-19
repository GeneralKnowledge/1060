"""Base model challenge, stage 1 (compatibility) for a locally served SHARINGAN blueprint.

Checks: every request accepted (no 4xx/5xx); how often the server had to repair our history (`notes`) or
fell back; chips conserved; reproducible (same seed -> same hands); latency; probs sum to 1; then a small
EXPLORATORY paired screen vs E1-A at the E1 dev table (not a gate).

    python research/sharingan_stage1.py --port 8090 --decks 40
"""
import argparse
import collections
import hashlib
import json
import random
import sys
import time

sys.path.insert(0, ".")
from poker.agents.sharingan import SharinganAgent, probs_to_buckets  # noqa: E402
from poker.environment.game import play_hand  # noqa: E402
from tournaments.opponents import make  # noqa: E402
from tournaments.runner import deck_for, paired_diff, run_match  # noqa: E402
from tournaments.seating import rotations  # noqa: E402


class Probe(SharinganAgent):
    stats = collections.Counter()
    lat = []
    prob_err = 0.0

    def act(self, obs):
        t = time.perf_counter()
        resp = self.query(obs)
        Probe.lat.append(time.perf_counter() - t)
        Probe.stats["decisions"] += 1
        Probe.stats[f"source:{resp.get('source')}"] += 1
        if resp.get("fallback_reason"):
            Probe.stats[f"fallback:{resp['fallback_reason']}"] += 1
        for n in resp.get("notes") or []:
            Probe.stats[f"note:{str(n)[:60]}"] += 1
        p = probs_to_buckets(obs, resp)
        Probe.prob_err = max(Probe.prob_err, abs(float(p.sum()) - 1))
        from poker.agents.sharingan import from_response
        return from_response(obs, resp)


def play(lineup_agents, seed, decks):
    digests = []
    for k in range(decks):
        deck = deck_for(seed, k)
        for i, a in enumerate(lineup_agents):
            a.rng.seed(seed * 1_000_003 + k * 31 + i)
        for rot in rotations(6):
            rec = play_hand([lineup_agents[a] for a in rot], deck, rng=random.Random(k))
            assert sum(rec.payoffs) == 0
            digests.append(hashlib.sha256(json.dumps([rec.payoffs, [(e.seat, e.kind, e.amount)
                                                     for e in rec.history]]).encode()).hexdigest()[:12])
    return digests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--decks", type=int, default=40)
    ap.add_argument("--screen-decks", type=int, default=300)
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    out = {}
    # 1) six SHARINGAN seats (its home ground) and 2) one SHARINGAN seat among the E1 opponents
    self6 = [Probe(i, url) for i in range(6)]
    d1 = play(self6, 21, a.decks)
    out["self_play"] = dict(Probe.stats)
    Probe.stats.clear()
    mixed = [Probe(0, url)] + [make(n, 100 + i) for i, n in enumerate(["random", "station", "tight", "aggressive", "balanced"])]
    d2 = play(mixed, 22, a.decks)
    out["vs_e1_opponents"] = dict(Probe.stats)
    # 3) reproducibility: replay the self-play hands with fresh agents
    d1b = play([Probe(i, url) for i in range(6)], 21, a.decks)
    out["reproducible"] = d1 == d1b
    lat = sorted(Probe.lat)
    out["latency_ms"] = {"median": round(1000 * lat[len(lat) // 2], 2), "p99": round(1000 * lat[int(len(lat) * .99)], 2)}
    out["max_prob_sum_error"] = Probe.prob_err
    # 4) exploratory paired screen vs E1-A at the E1 dev table
    opps = ["random", "station", "tight", "aggressive", "balanced"]
    t = time.time()
    s = run_match([f"sharingan:{a.port}"] + opps, a.screen_decks, 23, workers=4, chunk=25)
    e = run_match(["mathematical"] + opps, a.screen_decks, 23, workers=4, chunk=25)
    out["screen_vs_e1a_dev_seed23"] = {**paired_diff(s, e), "hands": a.screen_decks * 6,
                                       "sharingan_bb100_adj": s.get("bb100_adj", [None])[0] if isinstance(s.get("bb100_adj"), list) else None,
                                       "seconds": round(time.time() - t, 1), "note": "EXPLORATORY screen, not a gate"}
    print(json.dumps(out, indent=1))
    json.dump(out, open(f"results/sharingan_stage1_{a.port}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
