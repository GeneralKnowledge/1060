"""Promotion rules. They read Estimates only, never raw data, so they work with any
lab's estimator. A rule that needs an interval or p-value the estimator did not give
fails closed instead of guessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

from .evaluation import Estimate

Evidence = Mapping[str, Estimate]


@dataclass(frozen=True)
class Decision:
    ok: bool
    reason: str


class Rule(Protocol):
    def decide(self, ev: Evidence) -> Decision: ...


def _get(ev, key):
    if key not in ev:
        return None, Decision(False, f"no evidence for {key}")
    return ev[key], None


@dataclass(frozen=True)
class LowerBoundAbove:
    """Promote only if the interval's lower bound is above `threshold`."""

    threshold: float = 0.0
    key: str = "overall"

    def decide(self, ev):
        e, bad = _get(ev, self.key)
        if bad:
            return bad
        if e.lo is None:
            return Decision(False, f"{self.key}: estimator {e.method} reports no interval")
        if e.lo <= self.threshold:
            return Decision(False, f"{self.key}: lower bound {e.lo:.4g} <= {self.threshold:g}")
        return Decision(True, f"{self.key}: lower bound {e.lo:.4g} > {self.threshold:g}")


@dataclass(frozen=True)
class NonInferior:
    """Lower bound must be at or above `margin` (a negative number in the lab's own units)."""

    margin: float
    key: str = "overall"

    def decide(self, ev):
        e, bad = _get(ev, self.key)
        if bad:
            return bad
        if e.lo is None:
            return Decision(False, f"{self.key}: estimator {e.method} reports no interval")
        ok = e.lo >= self.margin
        return Decision(ok, f"{self.key}: lower bound {e.lo:.4g} {'>=' if ok else '<'} margin {self.margin:g}")


@dataclass(frozen=True)
class Significant:
    """Positive mean and two-sided p below alpha (for estimators that give a p-value)."""

    alpha: float = 0.05
    key: str = "overall"

    def decide(self, ev):
        e, bad = _get(ev, self.key)
        if bad:
            return bad
        if e.p is None:
            return Decision(False, f"{self.key}: estimator {e.method} reports no p-value")
        ok = e.mean > 0 and e.p < self.alpha
        return Decision(ok, f"{self.key}: mean {e.mean:.4g}, p {e.p:.3g} vs alpha {self.alpha:g}")


@dataclass(frozen=True)
class NoConditionWorse:
    """Every named stratum must not be significantly worse than its own margin:
    fails if a stratum's upper bound is below its margin.

    Strata and margins are explicit and required. A stratum missing from the
    evidence fails, and so does a stratum present in the evidence but not named
    here (unless listed in `ignore`, which is then visible in the rule itself), so a
    regression in one opponent group or game phase cannot be hidden by omission."""

    margins: Mapping[str, float]
    ignore: frozenset = frozenset()

    def __post_init__(self):
        if not self.margins:
            raise ValueError("NoConditionWorse needs explicitly named strata and margins")

    def decide(self, ev):
        present = {k.split(":", 1)[1] for k in ev if k.startswith("stratum:")}
        unnamed = present - set(self.margins) - set(self.ignore)
        if unnamed:
            return Decision(False, f"strata in evidence without a margin: {sorted(unnamed)}")
        for s, margin in sorted(self.margins.items()):
            e, bad = _get(ev, f"stratum:{s}")
            if bad:
                return bad
            if e.hi is None:
                return Decision(False, f"stratum {s}: estimator {e.method} reports no interval")
            if e.hi < margin:
                return Decision(False, f"stratum {s}: upper bound {e.hi:.4g} < margin {margin:g}")
        return Decision(True, f"no stratum significantly worse ({len(self.margins)} checked)")


@dataclass(frozen=True)
class All:
    rules: tuple

    def __init__(self, *rules):
        object.__setattr__(self, "rules", tuple(rules))

    def decide(self, ev):
        reasons = []
        for r in self.rules:
            d = r.decide(ev)
            if not d.ok:
                return d
            reasons.append(d.reason)
        return Decision(True, "; ".join(reasons))
