"""Sit & Go evaluation runner: paired tournament seeds, seat rotations, parallel workers, full histories.

A block = tournament t of a seed played six times, once per seat rotation (entrant e sits in seat
(e + r) % 6 in rotation r; the button starts on seat 5). The six rotations share the card sequence hand by
hand (`sng_deck(seed, t, h)`), so every entrant starts from every seat with the same cards. Blocks are
independent, so confidence intervals are over blocks. Two lineups run with the same seed and number of
tournaments see the same cards, so a slot can be compared between them block by block (paired).

Every agent is created fresh for each tournament from a seed derived from (seed, t, rotation, entrant):
results depend only on the seed, the lineup, the config and the code, never on the number of workers.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time

from experience.seeds import purpose_of_seed
from poker.evaluation.metrics import mean_ci
from poker.strategy.equity import preflop_percentile_table
from tournaments.opponents import make

from .config import PRESETS, SNGConfig
from .engine import depth_band, derive, play_tournament

STAGES = ("early", "middle", "late", "heads_up")
BANDS = ("<10bb", "10-20bb", "20-40bb", "40bb+")


class SeedPolicyError(ValueError):
    pass


def check_seed(seed: int, allow_heldout: bool = False, allow_confirm: bool = False) -> str:
    p = purpose_of_seed(seed)
    if p == "legacy":
        raise SeedPolicyError(f"seed {seed} is a burned legacy seed (1000-2999)")
    if p == "heldout" and not allow_heldout:
        raise SeedPolicyError(f"seed {seed} is held-out: benchmark runs only (allow_heldout=True)")
    if p == "confirm" and not allow_confirm:
        raise SeedPolicyError(f"seed {seed} is reserved for confirmation runs (allow_confirm=True)")
    return p


def seating_for(r: int, n: int) -> list[int]:
    """seating[seat] = entrant; entrant e sits in seat (e + r) % n."""
    return [(seat - r) % n for seat in range(n)]


def summarise(hist: dict) -> dict:
    """Per-entrant numbers of one tournament (scoring side: uses the full history)."""
    cfg = hist["config"]
    n = cfg["entrants"]
    prizes = SNGConfig.from_dict(cfg).prizes()
    hands = [0] * n
    bb_won = [0.0] * n
    adj_bb = [0.0] * n
    st_hands = [{s: 0 for s in STAGES} for _ in range(n)]
    st_bb = [{s: 0.0 for s in STAGES} for _ in range(n)]
    st_icm = [{s: 0.0 for s in STAGES} for _ in range(n)]  # tournament equity gained in that stage (buy-ins)
    band_hands = [{b: 0 for b in BANDS} for _ in range(n)]
    band_bb = [{b: 0.0 for b in BANDS} for _ in range(n)]
    locked: dict[int, float] = {}
    H = hist["hands"]
    seat_of = {e: s for s, e in enumerate(hist["seating"])}  # entrant -> seat
    for k, hd in enumerate(H):
        eq_before = [locked.get(e, hd["icm_before"][seat_of[e]]) for e in range(n)]
        if k + 1 < len(H):
            nxt = H[k + 1]["icm_before"]
            busted_now = set(hd["busted"])
            eq_after = []
            for e in range(n):
                if e in locked:
                    eq_after.append(locked[e])
                elif e in busted_now:
                    eq_after.append(hist["payout"][e])
                else:
                    eq_after.append(nxt[seat_of[e]])
        else:
            eq_after = list(hist["payout"])
        for e in hd["busted"]:
            locked[e] = hist["payout"][e]
        for i, e in enumerate(hd["entrants"]):
            b = hd["payoffs"][i] / hd["bb"]
            a = hd["allin_adj"][i] / hd["bb"]
            hands[e] += 1
            bb_won[e] += b
            adj_bb[e] += a
            st_hands[e][hd["stage"]] += 1
            st_bb[e][hd["stage"]] += b
            band = depth_band(hd["stacks"][i] / hd["bb"])
            band_hands[e][band] += 1
            band_bb[e][band] += b
        for e in range(n):
            st_icm[e][hd["stage"]] += (eq_after[e] - eq_before[e]) / cfg["buy_in"]
    paid = sum(1 for p in prizes if p > 0)
    return {"t": hist["t"], "rotation": hist["rotation"], "n_hands": hist["n_hands"], "digest": hist["digest"],
            "finish": hist["finish"], "payout": hist["payout"],
            "win": [1.0 if f == 1.0 else 0.0 for f in hist["finish"]],
            "itm": [1.0 if f <= paid else 0.0 for f in hist["finish"]],
            "hands": hands, "bb_won": bb_won, "adj_bb": adj_bb, "stage_hands": st_hands, "stage_bb": st_bb,
            "stage_icm": st_icm, "band_hands": band_hands, "band_bb": band_bb}


def _block(args):
    lineup, seed, t, cfg_d, allow_heldout, keep = args
    preflop_percentile_table()
    cfg = SNGConfig.from_dict(cfg_d)
    n = cfg.entrants
    out = []
    hists = []
    t0 = time.time()
    from poker.agents.sharingan import SharinganAgent
    d0, u0 = SharinganAgent.decisions, SharinganAgent.unrepresentable
    for r in range(n):
        agents = [make(spec, derive("sng-agent/1", seed, t, r, e) % (2**31), allow_heldout)
                  for e, spec in enumerate(lineup)]
        h = play_tournament(agents, seating_for(r, n), cfg, seed, t, r)
        out.append(summarise(h))
        if keep:
            h["agents"] = list(lineup)
            hists.append(h)
    adapter = (SharinganAgent.decisions - d0, SharinganAgent.unrepresentable - u0)
    return t, out, hists, time.time() - t0, adapter


def run_sng(lineup: list[str], seed: int, tournaments: int, cfg: SNGConfig | str = "standard", workers: int = 4,
            histories: str | None = None, allow_heldout: bool = False, allow_confirm: bool = False,
            progress: bool = False) -> dict:
    """Play `tournaments` blocks (x6 rotations). `histories`: path of a .jsonl.gz to write every history to."""
    cfg = PRESETS[cfg] if isinstance(cfg, str) else cfg
    purpose = check_seed(seed, allow_heldout, allow_confirm)
    assert len(lineup) == cfg.entrants
    jobs = [(lineup, seed, t, cfg.to_dict(), allow_heldout, histories is not None) for t in range(tournaments)]
    t0 = time.time()
    blocks: list = [None] * tournaments
    fh = None
    pending: dict[int, list] = {}
    nxt = 0
    if histories:
        os.makedirs(os.path.dirname(histories) or ".", exist_ok=True)
        import io
        fh = io.TextIOWrapper(gzip.GzipFile("", "wb", fileobj=open(histories, "wb"), mtime=0), encoding="utf-8")  # byte-identical reruns
    cpu = 0.0
    adapter = [0, 0]
    with mp.get_context("fork").Pool(workers) as pool:
        for done, (t, out, hists, secs, ad) in enumerate(pool.imap_unordered(_block, jobs), 1):
            blocks[t] = out
            adapter[0] += ad[0]
            adapter[1] += ad[1]
            cpu += secs
            if fh:  # write in tournament order so the file is identical whatever the worker count
                pending[t] = hists
                while nxt in pending:
                    for h in pending.pop(nxt):
                        fh.write(json.dumps(h, sort_keys=True, separators=(",", ":")) + "\n")
                    nxt += 1
            if progress and (done % max(1, tournaments // 10) == 0 or done == tournaments):
                print(f"  {done}/{tournaments} blocks  {time.time() - t0:.0f}s", flush=True)
    if fh:
        raw = fh.buffer.fileobj
        fh.close()
        raw.close()
    res = aggregate(lineup, blocks, cfg)
    res.update({"seed": seed, "seed_purpose": purpose, "tournaments_per_rotation": tournaments,
                "tournaments": tournaments * cfg.entrants, "config": cfg.to_dict(),
                "seconds": time.time() - t0, "cpu_seconds": cpu,
                "sharingan_adapter": {"decisions": adapter[0], "passive_unrepresentable": adapter[1]},
                "digests": [[s["digest"] for s in b] for b in blocks]})
    res["digest"] = hashlib.sha256(json.dumps(res["digests"]).encode()).hexdigest()[:16]
    res["_blocks"] = blocks
    return res


def _block_means(blocks, key, e):
    return [sum(s[key][e] for s in b) / len(b) for b in blocks]


def aggregate(lineup, blocks, cfg: SNGConfig) -> dict:
    n = cfg.entrants
    agents = []
    for e, spec in enumerate(lineup):
        row = {"slot": e, "name": spec}
        for key, label in (("win", "win_rate"), ("finish", "avg_finish"), ("itm", "itm_rate")):
            m, lo, hi = mean_ci(_block_means(blocks, key, e))
            row[label] = m
            row[label + "_ci95"] = [lo, hi]
        ret = [v / cfg.buy_in for v in _block_means(blocks, "payout", e)]
        m, lo, hi = mean_ci(ret)
        row["payout_return"] = m  # prize won per buy-in (1.0 = break even; no rake)
        row["payout_return_ci95"] = [lo, hi]
        row["roi"] = m - 1.0
        hands = sum(s["hands"][e] for b in blocks for s in b)
        row["hands"] = hands
        per_block_bb100 = []
        per_block_adj = []
        for b in blocks:
            hb = sum(s["hands"][e] for s in b)
            per_block_bb100.append(100 * sum(s["bb_won"][e] for s in b) / max(1, hb))
            per_block_adj.append(100 * sum(s["adj_bb"][e] for s in b) / max(1, hb))
        for key, vals in (("bb_per_100", per_block_bb100), ("allin_adj_bb_per_100", per_block_adj)):
            m, lo, hi = mean_ci(vals)
            row[key] = m
            row[key + "_ci95"] = [lo, hi]
        row["finish_dist"] = [sum(1 for b in blocks for s in b if s["finish"][e] == p) /
                              (len(blocks) * n) for p in range(1, n + 1)]
        row["by_stage"] = {}
        for st in STAGES:
            h = sum(s["stage_hands"][e][st] for b in blocks for s in b)
            bbw = sum(s["stage_bb"][e][st] for b in blocks for s in b)
            m, lo, hi = mean_ci([sum(s["stage_icm"][e][st] for s in b) / len(b) for b in blocks])
            row["by_stage"][st] = {"hands": h, "bb_per_100": 100 * bbw / h if h else None,
                                   "equity_per_tournament": m, "equity_ci95": [lo, hi]}
        row["by_depth"] = {}
        for band in BANDS:
            h = sum(s["band_hands"][e][band] for b in blocks for s in b)
            bbw = sum(s["band_bb"][e][band] for b in blocks for s in b)
            row["by_depth"][band] = {"hands": h, "bb_per_100": 100 * bbw / h if h else None}
        agents.append(row)
    nh = [s["n_hands"] for b in blocks for s in b]
    return {"lineup": list(lineup), "agents": agents,
            "hands_per_tournament": {"mean": sum(nh) / len(nh), "min": min(nh), "max": max(nh)}}


def paired(a: dict, b: dict, slot: int = 0) -> dict:
    """Slot `slot` in run a minus the same slot in run b, block by block (same seed, same cards)."""
    assert a["seed"] == b["seed"] and a["tournaments_per_rotation"] == b["tournaments_per_rotation"]
    assert a["config"] == b["config"]
    out = {}
    for key, label in (("payout", "payout_return"), ("win", "win_rate"), ("finish", "avg_finish")):
        d = [x - y for x, y in zip(_block_means(a["_blocks"], key, slot), _block_means(b["_blocks"], key, slot))]
        m, lo, hi = mean_ci(d)
        out[label] = {"diff": m, "ci95": [lo, hi]}
    return out


def team(blocks, slots: list[int], buy_in: float = 1.0) -> dict:
    """Mean payout return of a group of slots (e.g. three copies of one agent), interval over blocks."""
    vals = [sum(sum(s["payout"][e] for e in slots) / len(slots) for s in b) / len(b) / buy_in for b in blocks]
    m, lo, hi = mean_ci(vals)
    return {"slots": slots, "payout_return": m, "ci95": [lo, hi]}


def blocks_from_histories(path: str) -> list:
    """Rebuild per-block summaries from a history file (for analyses added after a run)."""
    by_t: dict[int, list] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            h = json.loads(line)
            by_t.setdefault(h["t"], []).append(summarise(h))
    return [sorted(by_t[t], key=lambda s: s["rotation"]) for t in sorted(by_t)]


def save(res: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump({k: v for k, v in res.items() if not k.startswith("_")}, f, indent=1)
