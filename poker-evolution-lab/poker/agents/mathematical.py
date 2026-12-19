"""E1-A: the mathematical agent.

Explainable decisions from public information and its own cards:
- preflop hand-strength table and position-aware opening ranges,
- Monte Carlo equity against *estimated opponent ranges* (not random hands),
- pot odds, stack-to-pot ratio and the number of opponents,
- discrete bet sizes,
- opponent tendencies with uncertainty (OpponentModel), used to
  narrow ranges, choose bluff frequencies and thin value bets.
"""
from __future__ import annotations

from ..environment.actions import CALL, FOLD, Action
from ..environment.observations import Obs, PublicResult
from ..strategy import bet_sizing as bs
from ..strategy.equity import preflop_rank
from ..strategy.pot_odds import required_equity, spr
from ..strategy.ranges import OPEN_WIDTH_6, equity_vs_ranges, seat_name
from .base import Agent, check_or_fold
from .opponent_model import OpponentModel


class MathematicalAgent(Agent):
    name = "mathematical"

    # Defaults tuned on dev seeds 1000-1002 against the E1 table (results/m1_dev_tuning.md).
    DEFAULTS = {
        "open_scale": 1.6,     # multiplies the position opening widths
        "value_hu": 0.50,      # equity to bet for value heads-up
        "value_step": 0.08,    # extra equity per additional opponent
        "cbet": 0.35,          # base continuation-bet frequency as preflop aggressor
        "semi": 0.15,          # extra bluff frequency with some equity (draws)
        "call_margin": -0.03,    # equity above pot odds required to call
        "raise_hu": 0.75,      # equity to raise for value heads-up
        "bet_frac": 1.0,       # value bet size (pot fraction)
        "exploit": 1.0,        # 0 = ignore opponent statistics, 1 = full adjustment
        "narrow": 0.5,         # 0 = opponents' bets do not narrow their range, 1 = full narrowing
        "position": 0.0,       # 0 = E1-A (no extra positional play); 1 = much looser/bluffier late, tighter early
    }

    def __init__(self, seed: int = 0, samples: int = 150, adapt: bool = True, params: dict | None = None):
        super().__init__(seed)
        self.p = {**self.DEFAULTS, **(params or {})}
        self.samples = samples
        self.adapt = adapt  # False = same agent with the opponent model frozen at priors
        self.model = OpponentModel()
        self.last: dict = {}

    def end_hand(self, result: PublicResult) -> None:
        if self.adapt:
            self.model.update(result)

    def explain(self) -> dict:
        return dict(self.last)

    # ------------------------------------------------------------------
    def _ranges(self, obs: Obs) -> tuple[list[float], list[float]]:
        """Estimated range of each live opponent: preflop width + post-flop board narrowing."""
        pre = [e for e in obs.history if e.street == 0]
        raisers = [e.seat for e in pre if e.kind == "r"]
        widths, keeps = [], []
        for s in range(obs.n_players):
            if s == obs.seat or not obs.active[s]:
                continue
            name = obs.players[s]
            raised = s in raisers
            reraised = raised and raisers.index(s) >= 1
            w = self.model.preflop_width(name, raised, reraised)
            if s == 1 and not any(e.seat == s and (e.kind == "r" or e.to_call > 0) for e in pre):
                w = 1.0  # big blind checked its option: any hand
            agg = self.model.get(name).est("agg")
            keep = 1.0
            for e in obs.history:
                if e.street >= 1 and e.seat == s:
                    if e.kind == "r":
                        keep *= min(0.8, max(0.3, 0.30 + 0.5 * agg))
                    elif e.kind == "c" and e.to_call > 0:
                        keep *= 0.75
            widths.append(max(0.02, w))
            keep = 1.0 - self.p["narrow"] * (1.0 - keep)
            keeps.append(max(0.05, keep))
        return widths, keeps

    def act(self, obs: Obs) -> Action:
        return self._preflop(obs) if obs.street == 0 else self._postflop(obs)

    def _preflop(self, obs: Obs) -> Action:
        r = preflop_rank(obs.hole)
        pos = seat_name(obs.seat, obs.n_players)
        pre = obs.street_events()
        raises = [e for e in pre if e.kind == "r"]
        limpers = [e for e in pre if e.kind == "c" and e.to_call > 0]
        self.last = {"street": 0, "rank": round(r, 3), "pos": pos, "raises": len(raises)}
        if not raises:
            pf = (obs.position() - 0.5) * 2  # -1 first to act post-flop .. +1 button
            width = min(1.0, OPEN_WIDTH_6.get(pos, 0.25) * self.p["open_scale"] * (1 + 0.5 * self.p["position"] * pf))
            if limpers:
                width *= 0.6
            if pos == "BB":
                width = 0.15  # raise the option with the top 15%
            if r >= 1 - width:
                self.last["why"] = "open"
                return bs.open_raise(obs, 2.5 if pos != "SB" else 3.0)
            self.last["why"] = "outside opening range"
            return check_or_fold(obs)
        widths, _ = self._ranges(obs)
        eq = equity_vs_ranges(obs.hole, [], widths, self.samples, self.rng)
        req = required_equity(obs.to_call, obs.pot)
        villain = obs.players[raises[-1].seat]
        self.last.update(eq=round(eq, 3), req=round(req, 3), widths=[round(w, 3) for w in widths])
        if len(raises) < 4 and eq >= 0.58 and len(widths) == 1 or eq >= 0.5 and len(widths) >= 2 and r > 0.97:
            self.last["why"] = "value re-raise"
            if len(raises) >= 3 or obs.my_stack + obs.my_bet <= 25 * obs.bb:
                return bs.all_in(obs)
            return bs.three_bet(obs, 3.0 if obs.position() >= 0.8 else 3.5)
        if self.adapt and len(raises) == 1 and 0.72 <= r < 0.88 and obs.position() >= 0.6:
            f = self.model.get(villain).est("fold_to_3bet")
            if f > 0.6 and self.rng.random() < (f - 0.6) * 2:
                self.last["why"] = f"light 3-bet (villain folds to 3-bets {f:.2f})"
                return bs.three_bet(obs)
        implied = 0.03 if (obs.hole[0][0] == obs.hole[1][0] or obs.hole[0][1] == obs.hole[1][1]) \
            and obs.to_call <= 0.06 * (obs.my_stack + obs.my_bet) else 0.0
        margin = 0.0 if obs.position() >= 0.8 else 0.03
        if eq + implied >= req + margin:
            self.last["why"] = "pot odds call"
            return Action(CALL)
        self.last["why"] = "equity below price"
        return Action(FOLD)

    def _postflop(self, obs: Obs) -> Action:
        widths, keeps = self._ranges(obs)
        n_opp = len(widths)
        eq = equity_vs_ranges(obs.hole, obs.board, widths, self.samples, self.rng, keeps)
        req = required_equity(obs.to_call, obs.pot)
        eff = min([obs.stacks[s] for s in range(obs.n_players) if obs.active[s] and s != obs.seat] or [0])
        ratio = spr(min(obs.my_stack, eff), obs.pot)
        opp_seats = [s for s in range(obs.n_players) if s != obs.seat and obs.active[s]]
        fold_est = min(self.model.get(obs.players[s]).est("fold_to_bet") for s in opp_seats) if self.adapt \
            else 0.45
        fold_est = 0.45 + self.p["exploit"] * (fold_est - 0.45)
        P = self.p
        self.last = {"street": obs.street, "eq": round(eq, 3), "req": round(req, 3), "spr": round(ratio, 2),
                     "n_opp": n_opp, "fold_est": round(fold_est, 3), "widths": [round(w, 3) for w in widths],
                     "keeps": [round(k, 2) for k in keeps]}
        last_street = obs.street == 3
        if obs.to_call == 0:
            vthr = P["value_hu"] + P["value_step"] * (n_opp - 1)
            vthr -= max(0.0, 0.45 - fold_est) * 0.4  # thinner value against players who do not fold
            if eq >= vthr:
                self.last["why"] = "value bet"
                if ratio < 1.2:
                    return bs.all_in(obs)
                return bs.bet(obs, P["bet_frac"])
            pre_aggressor = [e.seat for e in obs.history if e.street == 0 and e.kind == "r"][-1:] == [obs.seat]
            if n_opp == 1 and eq < 0.45:
                p = max(0.0, (fold_est - 0.40) * 2.5)
                if pre_aggressor and obs.street == 1:
                    p += P["cbet"]
                if not last_street and eq > 0.3:
                    p += P["semi"]  # semi-bluff with outs
                p *= 1 + 0.5 * P["position"] * (obs.position() - 0.5) * 2
                if self.rng.random() < min(0.7, p):
                    self.last["why"] = "bluff / continuation bet"
                    return bs.bet(obs, 0.5)
            self.last["why"] = "check"
            return Action(CALL)
        rthr = P["raise_hu"] + 0.07 * (n_opp - 1)
        if eq >= rthr:
            self.last["why"] = "value raise"
            if ratio < 2:
                return bs.all_in(obs)
            return bs.bet(obs, 1.0)
        margin = P["call_margin"] + (0.02 if last_street else 0.0) + 0.03 * (n_opp - 1)
        if eq >= req + margin:
            self.last["why"] = "pot odds call"
            return Action(CALL)
        self.last["why"] = "equity below price"
        return Action(FOLD)
