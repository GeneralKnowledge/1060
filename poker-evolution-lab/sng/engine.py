"""Six-entrant single-table Sit & Go on PokerKit.

PokerKit plays every hand (betting, minimum raises, all-ins, side pots, settlement, antes and short blinds)
through `poker.environment.game.play_hand` in tournament mode. This module only runs the tournament around
the hands: stacks carry over, the button moves, blinds and antes rise, busted players leave, places are
paid. Everything an agent sees is still an `Obs` (own cards + public information).

Seats and entrants: physical seats 0..5 around the table; `seating[seat]` = entrant (lineup index).
Button rule (simplified "moving button"): the button moves to the next seat that still has chips; the next
two live seats after it post the small and big blind. Heads-up the button posts the small blind and acts
first preflop (PokerKit's heads-up order). Players busted in the same hand are placed by their stack at
the start of that hand (bigger = better place); equal stacks share the places and split their prizes.

Cards: hand h of tournament t under seed s uses deck `sng_deck(s, t, h)` whatever the seating, so the
six seat rotations of a tournament (a block) see the same cards hand by hand until play diverges.
"""
from __future__ import annotations

import hashlib
import json
import random

from poker.environment.game import play_hand
from poker.strategy.cards import new_deck

from .config import SNGConfig
from .icm import icm

HISTORY_VERSION = "sng-history/1"


def derive(*parts) -> int:
    """Stable 63-bit seed from any tuple of ints/strings (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


def sng_deck(seed: int, t: int, hand_no: int) -> list[str]:
    # Domain-separated from the cash-game decks (tournaments.runner.deck_for), so no deck is shared.
    return new_deck(random.Random(derive("sng-deck/1", seed, t, hand_no)))


def stage_of(n_alive: int, avg_stack_bb: float, paid: int) -> str:
    """Tournament stage of a hand (same for everyone at the table)."""
    if n_alive == 2:
        return "heads_up"
    if n_alive <= paid + 1:  # bubble and in the money (4 and 3 left with a top-3 payout)
        return "late"
    return "early" if avg_stack_bb >= 25 else "middle"


def depth_band(stack_bb: float) -> str:
    return "<10bb" if stack_bb < 10 else "10-20bb" if stack_bb < 20 else "20-40bb" if stack_bb < 40 else "40bb+"


def _r(x: float) -> float:
    return round(float(x), 6)


def play_tournament(agents: list, seating: list[int], cfg: SNGConfig, seed: int, t: int, rotation: int,
                    names: list[str] | None = None, first_button: int | None = None) -> dict:
    """Play one SNG to the end. agents[e] = the agent object of entrant e. Returns the complete history."""
    n = cfg.entrants
    assert len(agents) == n and sorted(seating) == list(range(n))
    names = names or [f"P{e + 1}" for e in range(n)]
    stacks = [cfg.stack] * n  # by physical seat
    button = (n - 1) if first_button is None else first_button
    prizes = cfg.prizes()
    total = cfg.stack * n
    paid = sum(1 for p in prizes if p > 0)
    finish: dict[int, float] = {}  # entrant -> finishing place (ties share the mean place)
    payout: dict[int, float] = {}
    next_place = n  # worst place still to hand out
    hands = []
    h = 0
    while sum(1 for s in stacks if s > 0) > 1:
        if h >= cfg.max_hands:
            raise RuntimeError(f"tournament did not finish in {cfg.max_hands} hands")
        live = [s for s in range(n) if stacks[s] > 0]
        if h > 0 or stacks[button] == 0:
            button = next(s for s in ((button + k) % n for k in range(1, n + 1)) if stacks[s] > 0)
        # PokerKit index order: the live seats clockwise after the button, the button last (index m-1).
        order = [s for s in ((button + k) % n for k in range(1, n + 1)) if stacks[s] > 0]
        assert order[-1] == button and sorted(order) == live
        m = len(order)
        lv = cfg.level(h)
        start = [stacks[s] for s in order]
        ents = [seating[s] for s in order]
        icm_before = icm(stacks, prizes)
        avg_bb = total / m / lv.bb
        stage = stage_of(m, avg_bb, paid)
        deck = sng_deck(seed, t, h)
        rec = play_hand([agents[e] for e in ents], deck, sb=lv.sb, bb=lv.bb, ante=lv.ante, tournament=True,
                        stacks=start, players=[names[e] for e in ents], allin_samples=cfg.allin_samples,
                        rng=random.Random(derive("sng-allin/1", seed, t, rotation, h)))
        if sum(rec.payoffs) != 0:
            raise AssertionError("chips not conserved in a hand")
        for i, s in enumerate(order):
            stacks[s] = start[i] + rec.payoffs[i]
            if stacks[s] < 0:
                raise AssertionError("negative stack")
        if sum(stacks) != total:
            raise AssertionError("chips not conserved in the tournament")
        busted = [i for i in range(m) if stacks[order[i]] == 0]
        # Place this hand's busted players: smaller starting stack finishes worse; equal stacks tie.
        for st_val in sorted({start[i] for i in busted}):
            group = [ents[i] for i in busted if start[i] == st_val]
            places = list(range(next_place - len(group) + 1, next_place + 1))
            for e in group:
                finish[e] = sum(places) / len(places)
                payout[e] = sum(prizes[p - 1] for p in places) / len(places)
            next_place -= len(group)
        adj = rec.allin_adjusted()
        hands.append({
            "h": h, "level": h // cfg.hands_per_level, "sb": lv.sb, "bb": lv.bb, "ante": lv.ante,
            "button": button, "seats": order, "entrants": ents, "stacks": start,
            "antes": rec.antes, "blinds": rec.blinds,
            "hole": rec.hole, "board": rec.board, "burns": rec.burns,
            "actions": [[e.street, e.seat, e.kind, e.amount] for e in rec.history],
            "payoffs": list(rec.payoffs), "allin_adj": [_r(x) for x in adj],
            "showdown": rec.showdown, "busted": [ents[i] for i in busted],
            "stage": stage, "icm_before": [_r(x) for x in icm_before],
        })
        h += 1
    winner_seat = next(s for s in range(n) if stacks[s] > 0)
    w = seating[winner_seat]
    finish[w] = 1.0
    payout[w] = prizes[0]
    assert next_place == 1, "places not all handed out"
    out = {
        "version": HISTORY_VERSION, "config": cfg.to_dict(), "seed": seed, "t": t, "rotation": rotation,
        "seating": list(seating), "names": names, "first_button": (n - 1) if first_button is None else first_button,
        "hands": hands, "n_hands": len(hands),
        "finish": [finish[e] for e in range(n)], "payout": [_r(payout[e]) for e in range(n)],
    }
    out["digest"] = digest(out)
    return out


def digest(history: dict) -> str:
    body = {k: v for k, v in history.items() if k not in ("digest", "agents", "minutes")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
