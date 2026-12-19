"""Matched evidence and estimators.

The core matches blocks between two candidates and hands the paired differences to
an estimator. It does not decide what the statistics are: each lab supplies its own
estimator (a rating model over paired outcomes, a per-block CI, a sign test, ...). The estimators here
are generic reference ones a lab may use or ignore.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Hashable, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class Block:
    """One independently scored unit (a deal, an episode, a game pair).

    `id` must be identical for the same conditions across candidates (same seed,
    same start); `stratum` names the evaluation group the block belongs to.
    `payload` carries whatever the lab's estimator needs beyond `value`.
    """

    id: Hashable
    value: float
    stratum: str | None = None
    payload: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class Pair:
    id: Hashable
    a: Block
    b: Block

    @property
    def stratum(self) -> str | None:
        return self.a.stratum

    @property
    def diff(self) -> float:
        return self.b.value - self.a.value


@dataclass(frozen=True)
class Estimate:
    """What promotion rules read. `lo`/`hi` are the interval the estimator chose to
    report (None if it reports none); `p` is a two-sided p-value if it has one."""

    mean: float
    lo: float | None
    hi: float | None
    n: int
    method: str
    p: float | None = None
    extra: Mapping = field(default_factory=dict)


class Estimator(Protocol):
    name: str

    def __call__(self, pairs: Sequence[Pair]) -> Estimate: ...


class UnmatchedBlocks(ValueError):
    pass


def pair(a: Sequence[Block], b: Sequence[Block]) -> list[Pair]:
    """Match two candidates' blocks by id. Refuses duplicates, missing ids and
    blocks whose stratum differs between the two sides."""
    ia, ib = {}, {}
    for side, blocks in ((ia, a), (ib, b)):
        for x in blocks:
            if x.id in side:
                raise UnmatchedBlocks(f"duplicate block id {x.id!r}")
            side[x.id] = x
    if ia.keys() != ib.keys():
        only_a = sorted(map(repr, ia.keys() - ib.keys()))[:5]
        only_b = sorted(map(repr, ib.keys() - ia.keys()))[:5]
        raise UnmatchedBlocks(f"blocks not matched: only in a {only_a}, only in b {only_b}")
    out = []
    for k in ia:
        if ia[k].stratum != ib[k].stratum:
            raise UnmatchedBlocks(f"block {k!r} has stratum {ia[k].stratum!r} vs {ib[k].stratum!r}")
        out.append(Pair(k, ia[k], ib[k]))
    return out


def evidence(pairs: Sequence[Pair], estimator: Estimator, strata: bool = True) -> dict[str, Estimate]:
    """{"overall": est, "stratum:<name>": est, ...} for promotion rules."""
    ev = {"overall": estimator(pairs)}
    if strata:
        groups: dict[str, list[Pair]] = {}
        for p in pairs:
            if p.stratum is not None:
                groups.setdefault(p.stratum, []).append(p)
        for s, ps in sorted(groups.items()):
            ev[f"stratum:{s}"] = estimator(ps)
    return ev


# --- generic reference estimators ---------------------------------------------------

class NormalMeanCI:
    """Mean paired difference with a normal-approximation interval over blocks."""

    name = "normal"

    def __init__(self, z: float = 1.96):
        self.z = z

    def __call__(self, pairs):
        d = [p.diff for p in pairs]
        n = len(d)
        m = sum(d) / n if n else 0.0
        if n < 2:
            return Estimate(m, None, None, n, self.name)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
        h = self.z * sd / math.sqrt(n)
        return Estimate(m, m - h, m + h, n, self.name)


class BootstrapMeanCI:
    name = "bootstrap"

    def __init__(self, seed: int, resamples: int = 2000, level: float = 0.95):
        self.seed, self.resamples, self.level = seed, resamples, level

    def __call__(self, pairs):
        d = [p.diff for p in pairs]
        n = len(d)
        m = sum(d) / n if n else 0.0
        if n < 2:
            return Estimate(m, None, None, n, self.name)
        rng = random.Random(self.seed)
        ms = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(self.resamples))
        a = (1 - self.level) / 2
        return Estimate(m, ms[int(a * self.resamples)], ms[int((1 - a) * self.resamples) - 1], n, self.name)


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


class SignTest:
    """Mean difference plus a two-sided sign test on wins/losses; reports no interval."""

    name = "sign"

    def __call__(self, pairs):
        d = [p.diff for p in pairs]
        w, l_ = sum(x > 0 for x in d), sum(x < 0 for x in d)
        m = sum(d) / len(d) if d else 0.0
        return Estimate(m, None, None, len(d), self.name, p=sign_test_p(w, l_),
                        extra={"wins": w, "losses": l_, "ties": len(d) - w - l_})
