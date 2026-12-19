"""Adapter for an external, frozen Poker Sharingan blueprint served locally by `sharingan-serve`.

PokerKit stays the referee: we send the public history of the hand plus the agent's own hole cards
(never anyone else's) to a server on this machine, map its chosen action back to a legal PokerKit
action, and keep its mixed strategy (`probs`) as a teacher distribution over our 6 buckets.
Never point this at a hosted or public endpoint.
"""
from __future__ import annotations

import http.client
import json
import time
from urllib.parse import urlparse

import numpy as np

from ..environment.actions import CALL, FOLD, RAISE, Action
from .base import Agent

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def to_request(obs, hand_id: str, sample_seed: int, search: bool) -> dict:
    """Our Obs (seat 0 = small blind, button = n-1) -> TABLE_API request; amounts are street 'to' levels."""
    n, bb = obs.n_players, obs.bb
    if obs.blinds is not None:
        # Tournament hand: the blinds PokerKit actually posted (short stacks post less; heads-up seat 1, the
        # button, posts the small blind). The server has no antes: they are dead money it does not see, and
        # stacks are sent after the ante.
        sb = obs.sb
        street_to = list(obs.blinds)
        contributed = list(obs.blinds)  # unused for stacks in tournaments (see below)
    else:
        sb = bb // 2
        street_to = [0] * n
        contributed = [0] * n
        street_to[0], street_to[1] = sb, bb  # blinds (posted by PokerKit before any action)
        contributed[0], contributed[1] = sb, bb
    street = 0
    hist = []
    # Tournament only: a player all in for the ante alone never acts in PokerKit, but the server (which has no
    # antes) sees a 1-chip stack that must act preflop. Insert that player's all-in call where its turn comes.
    pending = []
    if obs.start_stacks is not None and n >= 3:
        pre_order = list(range(2, n)) + [0, 1]
        pending = [s for s in pre_order[:-2] if obs.start_stacks[s] - obs.antes[s] == 0]
        pos = {s: k for k, s in enumerate(pre_order)}
    last_pos = -1

    def flush(before_seat=None):
        nonlocal pending
        keep = []
        for s in pending:
            if before_seat is None or pos[s] < pos[before_seat]:
                hist.append({"seat": s, "type": "call"})
            else:
                keep.append(s)
        pending = keep

    for e in obs.history:
        if pending:
            if e.street > 0 or pos[e.seat] <= last_pos:
                flush()
            else:
                flush(e.seat)
                last_pos = pos[e.seat]
        if e.street != street:
            street, street_to = e.street, [0] * n
        bet_open = any(street_to) if street > 0 else True
        if e.kind == "f":
            hist.append({"seat": e.seat, "type": "fold"})
        elif e.kind == "c":
            hist.append({"seat": e.seat, "type": "call" if e.to_call > 0 else "check"})
            street_to[e.seat] += e.amount
            contributed[e.seat] += e.amount
        else:
            hist.append({"seat": e.seat, "type": "raise" if bet_open else "bet", "to": int(e.amount)})
            contributed[e.seat] += e.amount - street_to[e.seat]
            street_to[e.seat] = e.amount
    if pending:  # the hero acts now: players before it in the first preflop orbit have had their turn
        if obs.street > 0 or pos[obs.seat] <= last_pos:
            flush()
        else:
            flush(obs.seat)
    if obs.start_stacks is not None:
        # Chips behind before the blinds = start - ante (exact even after short all-in calls). A player all in
        # for the ante alone would be 0, which the server refuses: send 1 chip.
        players = [{"seat": s, "stack_start": max(1, int(obs.start_stacks[s] - obs.antes[s]))} for s in range(n)]
    else:
        players = [{"seat": s, "stack_start": int(obs.stacks[s] + contributed[s])} for s in range(n)]
    return {"hand_id": hand_id, "small_blind": sb, "big_blind": bb, "button_seat": n - 1, "hero_seat": obs.seat,
            "hole_cards": list(obs.hole), "board": list(obs.board), "players": players, "history": hist,
            "options": {"seed": sample_seed, "sample": True, "search": search, "include_probs": True}}


def from_response(obs, resp: dict) -> Action:
    a = resp["action"]
    t = a["type"]
    if t == "fold":
        return Action(FOLD)
    if t in ("check", "call"):
        return Action(CALL)
    return Action(RAISE, int(a["to"]))


def probs_to_buckets(obs, resp: dict) -> np.ndarray:
    from .teacher import bucket
    p = np.zeros(6, dtype=np.float32)
    for item in resp.get("probs", []):
        act = from_response(obs, {"action": item})
        p[bucket(obs, act)[0]] += item["p"]
    s = p.sum()
    return p / s if s > 0 else p


class UnrepresentableState(Exception):
    pass


class SharinganAgent(Agent):
    name = "sharingan"
    unrepresentable = 0  # per process: decisions answered by the adapter's passive action (see act)
    decisions = 0  # per process: all decisions

    def __init__(self, seed: int = 0, url: str = "http://127.0.0.1:8080", search: bool = False):
        super().__init__(seed)
        u = urlparse(url)
        if u.hostname not in LOCAL_HOSTS:
            raise ValueError("SHARINGAN adapter only talks to a local server")
        self.host, self.port, self.search = u.hostname, u.port or 80, search
        self.conn = None
        self.hand_no = 0
        self.last = {}

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.hand_no += 1

    def __getstate__(self):  # copies (counterfactual replays) open their own connection
        d = dict(self.__dict__)
        d["conn"] = None
        return d

    def query(self, obs) -> dict:
        body = json.dumps(to_request(obs, f"h{self.hand_no}", self.rng.getrandbits(31), self.search))
        for attempt in range(2):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
                self.conn.request("POST", "/v1/act", body, {"content-type": "application/json"})
                r = self.conn.getresponse()
                data = json.loads(r.read())
                if r.status in (429, 503) and attempt == 0:
                    time.sleep(float(data.get("error", {}).get("details", {}).get("retry_after_s", 0.1)) + 0.05)
                    continue
                if r.status == 422:
                    raise UnrepresentableState(data)
                if r.status != 200:
                    raise RuntimeError(f"sharingan-serve {r.status}: {data}")
                return data
            except (http.client.HTTPException, ConnectionError, OSError):
                self.conn = None
                if attempt:
                    raise
        raise RuntimeError("unreachable")

    def act(self, obs):
        SharinganAgent.decisions += 1
        try:
            resp = self.query(obs)
        except UnrepresentableState as ex:
            # Tournament states the server cannot express (it has no antes: e.g. both blinds all in for the
            # ante, so nobody posted a blind). Counted and reported; never happens in cash games, where it raises.
            if obs.start_stacks is None:
                raise RuntimeError(f"sharingan-serve 422: {ex.args[0]}") from None
            SharinganAgent.unrepresentable += 1
            self.last = {"source": "adapter_passive", "fallback": "unrepresentable tournament state",
                         "notes": [ex.args[0].get("error", {}).get("code")]}
            return Action(CALL) if obs.to_call == 0 else Action(FOLD)
        self.last = {"source": resp.get("source"), "fallback": resp.get("fallback_reason"),
                     "notes": resp.get("notes")}
        return from_response(obs, resp)
