"""What the chess lab would supply: its own estimator (pentanomial Elo over game pairs).
Lives in the lab, not the core; here only to prove the core accepts it."""

import math

from evolution_core.evaluation import Estimate


def elo(score: float) -> float:
    s = min(max(score, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / s - 1)


class PentanomialElo:
    """Each block is one opening played twice with colours reversed; payload
    'pair_score' in {0, .25, .5, .75, 1} is the candidate's score over the pair."""

    name = "pentanomial"

    def __call__(self, pairs):
        s = [p.b.payload["pair_score"] for p in pairs]
        n = len(s)
        mu = sum(s) / n
        var = sum((x - mu) ** 2 for x in s) / n
        h = 1.96 * math.sqrt(var / n)
        counts = [sum(1 for x in s if abs(x - k / 4) < 1e-9) for k in range(5)]
        return Estimate(elo(mu), elo(mu - h), elo(mu + h), n, self.name, extra={"pentanomial": counts, "score": mu})
