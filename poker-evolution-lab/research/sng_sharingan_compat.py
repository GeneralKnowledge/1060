"""SNG compatibility check for the frozen SHARINGAN B-local blueprint (local server, blueprint only).

Plays whole Sit & Gos (standard schedule with antes, and the no-ante schedule) and counts: requests refused
(any non-200 stops the run), the server's repair notes and fallbacks, the share of decisions the server sees
an approximated state (antes hidden, 1-chip stand-in for an ante all-in), latency, and whether a rerun
gives the same histories. Every history is also checked by the independent replay.

    python research/sng_sharingan_compat.py --port 8090 --tournaments 3
"""
import argparse
import collections
import json
import sys
import time

sys.path.insert(0, ".")
from poker.agents.sharingan import SharinganAgent, to_request  # noqa: E402
from sng.config import PRESETS  # noqa: E402
from sng.engine import derive, play_tournament  # noqa: E402
from sng.replay import check_history  # noqa: E402
from sng.runner import seating_for  # noqa: E402
from tournaments.opponents import make  # noqa: E402

STATS = collections.Counter()
LAT = []


class Probe(SharinganAgent):
    def act(self, obs):
        req = to_request(obs, "h", 0, False)
        if obs.ante:
            STATS["decisions_with_hidden_antes"] += 1
        if any(p["stack_start"] == 1 and obs.start_stacks[p["seat"]] - obs.antes[p["seat"]] == 0
               for p in req["players"]):
            STATS["decisions_with_ante_allin_standin"] += 1
        if obs.n_players < 6:
            STATS[f"decisions_{obs.n_players}_handed"] += 1
        if any(s > 150 * obs.bb for s in obs.stacks):
            STATS["decisions_with_stack_over_150bb"] += 1
        t = time.perf_counter()
        a = super().act(obs)
        LAT.append(time.perf_counter() - t)
        STATS["decisions"] += 1
        if self.last.get("source") == "adapter_passive":
            STATS["adapter_passive_unrepresentable"] += 1
        STATS[f"source:{self.last.get('source')}"] += 1
        if self.last.get("fallback"):
            STATS[f"fallback:{self.last['fallback']}"] += 1
        for n in self.last.get("notes") or []:
            STATS[f"note:{str(n)[:70]}"] += 1
        return a


def run(lineup, port, cfg, tournaments, seed):
    digests, problems = [], 0
    for t in range(tournaments):
        for r in range(6):
            ags = [Probe(derive("sng-agent/1", seed, t, r, e) % 2**31, f"http://127.0.0.1:{port}")
                   if s == "sharingan" else make(s, derive("sng-agent/1", seed, t, r, e) % 2**31)
                   for e, s in enumerate(lineup)]
            h = play_tournament(ags, seating_for(r, 6), cfg, seed, t, r)
            p = check_history(h)
            problems += len(p)
            digests.append(h["digest"])
    return digests, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--tournaments", type=int, default=3)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out", default="results/sng/sharingan_compat.json")
    a = ap.parse_args()
    out = {"seed": a.seed, "tournaments_per_rotation": a.tournaments, "runs": {}}
    lineups = {"sharingan + E1 table": ["sharingan", "random", "station", "tight", "aggressive", "balanced"],
               "6 x sharingan": ["sharingan"] * 6}
    for cname in ("standard", "noante"):
        for lname, lineup in lineups.items():
            STATS.clear()
            LAT.clear()
            t0 = time.time()
            d1, p1 = run(lineup, a.port, PRESETS[cname], a.tournaments, a.seed)
            d2, p2 = run(lineup, a.port, PRESETS[cname], a.tournaments, a.seed)
            LAT.sort()
            out["runs"][f"{cname} / {lname}"] = {
                "stats": dict(STATS), "replay_problems": p1 + p2, "reproducible": d1 == d2,
                "latency_ms": {"median": 1000 * LAT[len(LAT) // 2], "p99": 1000 * LAT[int(len(LAT) * 0.99)]},
                "seconds": time.time() - t0}
            print(cname, lname, json.dumps(out["runs"][f"{cname} / {lname}"])[:600], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
