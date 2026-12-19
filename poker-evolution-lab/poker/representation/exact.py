"""C0 layer 1: the exact game state, losslessly packed.

Everything needed to decide legality and replay a decision: cards, legal actions, pot,
stacks, bets, betting history, position, public player names. `decode(encode(obs)) == obs`
(tested). Nothing here is estimated or rounded.
"""
from __future__ import annotations

import struct

from ..environment.observations import Event, Obs
from ..strategy.cards import DECK

_CARD = {c: i for i, c in enumerate(DECK)}
_KIND = {"f": 0, "c": 1, "r": 2}
_KIND_R = {v: k for k, v in _KIND.items()}
_HEAD = struct.Struct("<BBBBBIIIIIII")  # seat n street button flags bb pot to_call my_bet my_stack min_r max_r
_EV = struct.Struct("<BBBIII")


def encode(obs: Obs) -> bytes:
    if obs.start_stacks is not None:
        raise ValueError("tournament Obs (antes, posted blinds) are outside the C0 cash-game exact format")
    flags = (1 if obs.can_fold else 0) | (2 if obs.can_raise else 0)
    out = [_HEAD.pack(obs.seat, obs.n_players, obs.street, obs.button, flags, obs.bb, obs.pot, obs.to_call,
                      obs.my_bet, obs.my_stack, obs.min_raise_to, obs.max_raise_to)]
    out.append(bytes(_CARD[c] for c in obs.hole))
    out.append(bytes([len(obs.board)]) + bytes(_CARD[c] for c in obs.board))
    n = obs.n_players
    out.append(struct.pack(f"<{n}I{n}I", *obs.bets, *obs.stacks))
    out.append(struct.pack("<H", sum(1 << i for i, a in enumerate(obs.active) if a)))
    out.append(struct.pack("<H", len(obs.history)))
    for e in obs.history:
        out.append(_EV.pack(e.street, e.seat, _KIND[e.kind], e.amount, e.pot_before, e.to_call))
    for name in obs.players:
        b = name.encode()
        out.append(bytes([len(b)]) + b)
    return b"".join(out)


def decode(buf: bytes) -> Obs:
    (seat, n, street, button, flags, bb, pot, to_call, my_bet, my_stack, min_r, max_r) = _HEAD.unpack_from(buf, 0)
    p = _HEAD.size
    hole = [DECK[buf[p]], DECK[buf[p + 1]]]
    p += 2
    nb = buf[p]
    board = [DECK[b] for b in buf[p + 1:p + 1 + nb]]
    p += 1 + nb
    vals = struct.unpack_from(f"<{n}I{n}I", buf, p)
    p += 8 * n
    bets, stacks = list(vals[:n]), list(vals[n:])
    (mask,) = struct.unpack_from("<H", buf, p)
    p += 2
    active = [bool(mask >> i & 1) for i in range(n)]
    (ne,) = struct.unpack_from("<H", buf, p)
    p += 2
    hist = []
    for _ in range(ne):
        s, se, k, amt, pb, tc = _EV.unpack_from(buf, p)
        p += _EV.size
        hist.append(Event(s, se, _KIND_R[k], amt, pb, tc))
    players = []
    for _ in range(n):
        ln = buf[p]
        players.append(buf[p + 1:p + 1 + ln].decode())
        p += 1 + ln
    return Obs(seat=seat, n_players=n, hole=hole, board=board, street=street, pot=pot, to_call=to_call,
               my_bet=my_bet, my_stack=my_stack, bets=bets, stacks=stacks, active=active,
               can_fold=bool(flags & 1), can_raise=bool(flags & 2), min_raise_to=min_r, max_raise_to=max_r,
               bb=bb, history=hist, button=button, players=players)
