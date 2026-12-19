"""Independent check of a tournament history: replays it from the record alone, with no agents.

Every hand is rebuilt in a fresh PokerKit state from the recorded stacks, forced bets, cards and actions;
each recorded action must be made by the seat PokerKit says is to act and must be legal, and the replayed
payoffs must equal the recorded ones. Around the hands it re-derives what the tournament layer decided:
stacks carried over, the button rule, the blind/ante schedule, eliminations, places and payouts.
Returns a list of problems (empty = the history is complete and consistent).
"""
from __future__ import annotations

import warnings

from pokerkit import Mode, NoLimitTexasHoldem

from poker.environment.game import AUTOMATIONS

from .config import SNGConfig
from .icm import icm


def replay_hand(hd: dict) -> list[int]:
    m = len(hd["seats"])
    st = NoLimitTexasHoldem.create_state(AUTOMATIONS, True, hd["ante"], (hd["sb"], hd["bb"]), hd["bb"],
                                         tuple(hd["stacks"]), m, mode=Mode.TOURNAMENT)
    burns = list(hd["burns"])
    board = list(hd["board"])
    acts = [tuple(a) for a in hd["actions"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for hole in hd["hole"]:
            st.deal_hole("".join(hole))
        while st.status:
            if st.can_burn_card():
                st.burn_card(burns.pop(0))
                continue
            if st.can_deal_board():
                k = 3 if st.street_index == 1 else 1
                st.deal_board("".join(board[:k]))
                board = board[k:]
                continue
            if not acts:
                raise AssertionError("history ends while PokerKit still needs an action")
            street, i, kind, amt = acts.pop(0)
            if st.actor_index != i or st.street_index != street:
                raise AssertionError(f"recorded actor {i} street {street}, PokerKit expects "
                                     f"{st.actor_index} street {st.street_index}")
            if kind == "f":
                st.fold()
            elif kind == "r":
                if not st.can_complete_bet_or_raise_to(amt):
                    raise AssertionError(f"illegal raise to {amt}")
                st.complete_bet_or_raise_to(amt)
            else:
                if st.checking_or_calling_amount != amt:
                    raise AssertionError("recorded call amount differs from PokerKit's")
                st.check_or_call()
    if acts or burns or board:
        raise AssertionError("unused actions or cards in the record")
    return list(st.payoffs)


def check_history(hist: dict) -> list[str]:
    cfg = SNGConfig.from_dict(hist["config"])
    n = cfg.entrants
    problems = []
    seating = hist["seating"]
    stacks = [cfg.stack] * n
    button = hist["first_button"]
    prizes = cfg.prizes()
    busted_order: list[list[tuple[int, int]]] = []  # per hand: (entrant, start stack)
    for h, hd in enumerate(hist["hands"]):
        tag = f"hand {h}"
        if hd["h"] != h:
            problems.append(f"{tag}: hand numbers not consecutive")
        lv = cfg.level(h)
        if (hd["sb"], hd["bb"], hd["ante"]) != (lv.sb, lv.bb, lv.ante):
            problems.append(f"{tag}: forced bets differ from the schedule")
        if h > 0 or stacks[button] == 0:
            button = next(s for s in ((button + k) % n for k in range(1, n + 1)) if stacks[s] > 0)
        order = [s for s in ((button + k) % n for k in range(1, n + 1)) if stacks[s] > 0]
        if hd["button"] != button or hd["seats"] != order:
            problems.append(f"{tag}: button/seat order {hd['button']} {hd['seats']} != {button} {order}")
            break
        if hd["entrants"] != [seating[s] for s in order] or hd["stacks"] != [stacks[s] for s in order]:
            problems.append(f"{tag}: entrants or starting stacks do not carry over")
            break
        cards = [c for hole in hd["hole"] for c in hole] + hd["board"] + hd["burns"]
        if len(set(cards)) != len(cards):
            problems.append(f"{tag}: a card is dealt twice")
        if [round(x, 6) for x in icm(stacks, prizes)] != hd["icm_before"]:
            problems.append(f"{tag}: ICM equity differs")
        try:
            pay = replay_hand(hd)
        except Exception as ex:  # noqa: BLE001
            problems.append(f"{tag}: replay failed: {ex}")
            break
        if pay != hd["payoffs"]:
            problems.append(f"{tag}: replayed payoffs {pay} != recorded {hd['payoffs']}")
        for i, s in enumerate(order):
            stacks[s] += pay[i]
        bust = [(hd["entrants"][i], hd["stacks"][i]) for i, s in enumerate(order) if stacks[s] == 0]
        if sorted(e for e, _ in bust) != sorted(hd["busted"]):
            problems.append(f"{tag}: busted players differ")
        busted_order.append(bust)
        if sum(stacks) != cfg.stack * n:
            problems.append(f"{tag}: chips not conserved")
    if sum(1 for s in stacks if s > 0) != 1:
        problems.append("tournament does not end with one player holding all chips")
        return problems
    # Re-derive places and payouts.
    finish, payout = {}, {}
    nxt = n
    for bust in busted_order:
        for v in sorted({sv for _, sv in bust}):
            group = [e for e, sv in bust if sv == v]
            places = list(range(nxt - len(group) + 1, nxt + 1))
            for e in group:
                finish[e] = sum(places) / len(places)
                payout[e] = round(sum(prizes[p - 1] for p in places) / len(places), 6)
            nxt -= len(group)
    w = seating[next(s for s in range(n) if stacks[s] > 0)]
    finish[w], payout[w] = 1.0, round(prizes[0], 6)
    if [finish.get(e) for e in range(n)] != hist["finish"]:
        problems.append("finishing places differ")
    if [payout.get(e) for e in range(n)] != hist["payout"]:
        problems.append("payouts differ")
    if abs(sum(hist["payout"]) - cfg.prize_pool) > 1e-6:
        problems.append("payouts do not add up to the prize pool")
    return problems
