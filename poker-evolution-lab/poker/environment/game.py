"""Six-max (or any 2-9 player) No-Limit Hold'em on PokerKit.

PokerKit owns the rules: betting order, minimum raises, all-ins, side pots and
showdown settlement. We only deal the cards (from a seeded deck, so hands can be
replayed and dealt in duplicate) and translate between PokerKit and agents.
"""
from __future__ import annotations

import random
import warnings

from pokerkit import Automation, Mode, NoLimitTexasHoldem

from .actions import CALL, FOLD, RAISE, Action
from .observations import Event, HandRecord, Obs, PublicResult

AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


def _cs(c) -> str:
    return f"{c.rank}{c.suit}"


def _board(st) -> list[str]:
    return [_cs(c[0]) if isinstance(c, list) else _cs(c) for c in st.board_cards]


def play_hand(agents, deck: list[str], stack: int = 10000, sb: int = 50, bb: int = 100,
              allin_samples: int = 0, rng: random.Random | None = None,
              players: list[str] | None = None, stacks: list[int] | None = None,
              ante: int = 0, tournament: bool = False) -> HandRecord:
    """Play one hand. agents[i] sits in PokerKit seat i (0 = small blind, n-1 = button).

    Cash games start every hand from equal stacks (no carry-over). Tournaments pass `stacks`,
    a uniform per-player `ante` and `tournament=True` (PokerKit tournament mode: no run-it-twice).
    Heads-up, PokerKit seat 1 (the button) posts the small blind and acts first preflop.
    Illegal choices are corrected, never rejected: a fold when checking is free
    becomes a check, a raise when raising is closed becomes a call, raise sizes
    are clamped to the legal range.
    """
    n = len(agents)
    players = list(players or [f"p{i}" for i in range(n)])
    start = list(stacks or [stack] * n)
    st = NoLimitTexasHoldem.create_state(
        AUTOMATIONS, True, ante, (sb, bb), bb, tuple(start), n,
        mode=Mode.TOURNAMENT if tournament else Mode.CASH_GAME
    )
    # Forced bets as PokerKit posted them (a short stack posts less than the full ante or blind).
    antes_paid = [0] * n
    for op in st.operations:
        if type(op).__name__ == "AntePosting":
            antes_paid[op.player_index] += op.amount
    blinds_paid = list(st.bets)
    pos = 0

    def take(k: int) -> list[str]:
        nonlocal pos
        out = deck[pos:pos + k]
        pos += k
        return out

    holes = [take(2) for _ in range(n)]
    for h in holes:
        st.deal_hole("".join(h))
    history: list[Event] = []
    burns: list[str] = []
    button = n - 1
    allin_equity = None
    allin_pot = 0
    allin_invested: list[int] = []
    for i, a in enumerate(agents):
        a.new_hand(i, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PokerKit warns when we choose the cards
        while st.status:
            if st.can_burn_card():
                c = take(1)[0]
                burns.append(c)
                st.burn_card(c)
                continue
            if st.can_deal_board():
                if allin_equity is None and allin_samples:
                    alive = [i for i in range(n) if st.statuses[i]]
                    can_bet = [i for i in alive if st.stacks[i] > 0]
                    if len(alive) > 1 and len(can_bet) <= 1:  # all-in: no more betting possible
                        from ..strategy.equity import showdown_equity
                        allin_equity = showdown_equity(
                            [holes[i] if i in alive else None for i in range(n)],
                            _board(st), allin_samples, rng or random.Random(0))
                        allin_pot = st.total_pot_amount
                        allin_invested = [start[k] - st.stacks[k] for k in range(n)]
                st.deal_board("".join(take(3 if st.street_index == 1 else 1)))
                continue
            if st.can_select_runout_count():
                # Cash-game all-in: players may choose to run it more than once. We always run once.
                st.select_runout_count(1)
                continue
            if st.actor_index is None:
                raise RuntimeError("PokerKit state has no actor and nothing to do")
            i = st.actor_index
            pot = st.total_pot_amount
            can_raise = st.can_complete_bet_or_raise_to()
            to_call = st.checking_or_calling_amount
            obs = Obs(
                seat=i, n_players=n, hole=list(holes[i]), board=_board(st), street=st.street_index,
                pot=pot, to_call=to_call, my_bet=st.bets[i], my_stack=st.stacks[i],
                bets=list(st.bets), stacks=list(st.stacks), active=list(st.statuses),
                can_fold=st.can_fold() and to_call > 0, can_raise=can_raise,
                min_raise_to=st.min_completion_betting_or_raising_to_amount if can_raise else 0,
                max_raise_to=st.max_completion_betting_or_raising_to_amount if can_raise else 0,
                bb=bb, history=list(history), button=button, players=players,
            )
            if tournament:  # cash-game Obs stay exactly as before (the C0 exact layer encodes those)
                obs.sb, obs.ante, obs.blinds, obs.antes, obs.start_stacks = \
                    sb, ante, list(blinds_paid), list(antes_paid), list(start)
            act: Action = agents[i].act(obs)
            street = st.street_index
            if act.kind == FOLD and obs.can_fold:
                st.fold()
                history.append(Event(street, i, FOLD, 0, pot, to_call))
            elif act.kind == RAISE and can_raise:
                amt = max(obs.min_raise_to, min(obs.max_raise_to, int(act.amount)))
                st.complete_bet_or_raise_to(amt)
                history.append(Event(street, i, RAISE, amt, pot, to_call))
            else:
                st.check_or_call()
                history.append(Event(street, i, CALL, to_call, pot, to_call))
    folded = {e.seat for e in history if e.kind == FOLD}
    alive = [i not in folded for i in range(n)]
    showdown = alive if sum(alive) > 1 else [False] * n
    board = _board(st)
    rec = HandRecord(list(st.payoffs), holes, board, showdown, history, allin_equity, allin_pot,
                     allin_invested, burns=burns, antes=antes_paid, blinds=blinds_paid)
    public = PublicResult(list(st.payoffs), board,
                          [list(holes[i]) if showdown[i] else None for i in range(n)],
                          list(history), n, bb, players)
    for a in agents:
        a.end_hand(public)
    return rec
