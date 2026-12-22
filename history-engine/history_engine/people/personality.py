"""Personality: dimensions with intensities, skills, drift, and a readable "why".

A personality is a set of dimensions, each an intensity from 0 to 1 (0.5 is
ordinary). Dimensions are not exclusive: someone can be both ambitious and
loyal. The dimensions, their words at each end, and how they feed skills come
from the content pack, so another era can redefine them without code.

Historical people get curated profiles (status `inferred`, with a note of the
documented behaviour behind each number). Generated people get a profile drawn
from their persistent id, so the same person has the same nature in every
timeline; experience then moves it (drift) differently in each.
"""

from __future__ import annotations

import hashlib
import math
import random


def stable_rng(*parts) -> random.Random:
    """A random source fixed by its key: the same key gives the same draws in any timeline."""
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def draw(pack: dict, key: str, parents: list[dict] | None = None, fixed: dict | None = None) -> dict:
    """The legacy dimensions of a generated person. Children lean towards their parents' mean.

    A dimension marked `retired` (an overall score such as `morality`, which the catalogue replaced with
    independent traits) is still drawn, so every later dimension keeps the value it always had, and then
    dropped: nobody carries it."""
    rng = stable_rng(pack["pack"]["id"], "personality", key)
    sd = pack["personality"].get("spread", 0.18)
    her = pack["personality"].get("heritability", 0.4)
    out = {}
    for d in pack["personality"]["dimension"]:
        k = d["id"]
        vals = [p[k] for p in parents or [] if k in p]
        mean = 0.5 + her * (sum(vals) / len(vals) - 0.5) if vals else 0.5
        x = round(clamp(rng.gauss(mean, sd), 0.02, 0.98), 2)
        if not d.get("retired"):
            out[k] = x
    out.update({k: x for k, x in (fixed or {}).items() if k in out})
    return out


def translate(pack: dict, fixed: dict | None) -> dict:
    """A curated profile written with retired dimensions, in catalogue traits: `morality = 0.8` becomes each
    trait the pack's `[personality.retired]` lists for it, unless the profile sets that trait itself."""
    fixed = dict(fixed or {})
    for old, new in pack["personality"].get("retired", {}).items():
        if old in fixed:
            x = fixed.pop(old)
            for t in new:
                fixed.setdefault(t, x)
    return fixed


def person_nature(pack: dict, key: str, parents: list[dict] | None = None, fixed: dict | None = None) -> dict:
    """A generated person's whole nature: the legacy dimensions, then the catalogue's other traits drawn
    conditional on them. `parents` are the parents' natures; `fixed` a curated profile (retired names allowed)."""
    fixed = translate(pack, fixed)
    persona = draw(pack, key, parents, fixed)
    prof = [profile_of(pack, q) for q in parents or []]
    persona.update(draw_traits(pack, key, persona, prof or None, fixed))
    return persona


def persona_keys(pack: dict) -> set[str]:
    """The names a person's traits are stored under: the live legacy dimensions and the catalogue's own traits."""
    return ({d["id"] for d in pack["personality"]["dimension"] if not d.get("retired")}
            | {t["id"] for t in catalogue(pack) if not t.get("legacy")})


def catalogue(pack: dict) -> list[dict]:
    """The trait catalogue (pack `[[personality.trait]]`): independent axes, each with a group and words for its
    ends. A trait with `legacy` is carried by that older dimension of `persona`; the rest live in `Person.traits`."""
    return pack["personality"].get("trait", [])


def correlation(pack: dict, ids: list[str]) -> list[list[float]]:
    """The correlation matrix over `ids` from the pack's `[personality.correlation]` pairs ("a|b" = r)."""
    pos = {k: i for i, k in enumerate(ids)}
    R = [[1.0 if i == j else 0.0 for j in range(len(ids))] for i in range(len(ids))]
    for pair, r in pack["personality"].get("correlation", {}).items():
        a, b = pair.split("|")
        if a in pos and b in pos:
            R[pos[a]][pos[b]] = R[pos[b]][pos[a]] = float(r)
    return R


def _cholesky(A: list[list[float]]) -> list[list[float]]:
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if s <= 1e-12:
                    raise ValueError("trait correlations are not a valid correlation matrix")
                L[i][i] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    """A x = b for a small symmetric positive-definite A (Cholesky, forward then back substitution)."""
    L = _cholesky(A)
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x


def draw_traits(pack: dict, key: str, persona: dict, parents: list[dict] | None = None,
                fixed: dict | None = None) -> dict:
    """The catalogue traits a person has beyond their legacy dimensions, drawn from their own seeded stream.

    All traits share one correlated normal model (`[personality.correlation]`). The legacy traits are already
    drawn (`persona`), so the new ones are drawn conditional on them: an ambitious person leans a little
    towards dominance, never all the way. Children lean towards their parents' mean (the same heritability as
    the legacy draw); `parents` are their full profiles (`profile`). The stream is keyed apart from `draw`, so
    adding traits changes nobody's legacy values. `fixed` may set any new trait by id (a curated profile)."""
    cat = catalogue(pack)
    if not cat:
        return {}
    sd = pack["personality"].get("spread", 0.18)
    her = pack["personality"].get("heritability", 0.4)
    fixed = fixed or {}

    def mean(tid):
        vals = [p[tid] for p in (parents or []) if tid in p]
        return 0.5 + her * (sum(vals) / len(vals) - 0.5) if vals else 0.5

    known = [t["id"] for t in cat if t.get("legacy") and t["legacy"] in persona]
    legacy = {t["id"]: t["legacy"] for t in cat if t.get("legacy")}
    zk = [(persona[legacy[tid]] - mean(tid)) / sd for tid in known]
    new = [t["id"] for t in cat if t["id"] not in known]
    R = correlation(pack, known + new)
    k = len(known)
    Rkk = [row[:k] for row in R[:k]]
    Rnk = [row[:k] for row in R[k:]]
    Rnn = [row[k:] for row in R[k:]]
    if k:
        w = [_solve(Rkk, [Rnk[i][j] for j in range(k)]) for i in range(len(new))]     # rows of Rnk Rkk^-1
        mu = [sum(w[i][j] * zk[j] for j in range(k)) for i in range(len(new))]
        S = [[Rnn[i][j] - sum(w[i][m] * Rnk[j][m] for m in range(k)) for j in range(len(new))] for i in range(len(new))]
    else:
        mu, S = [0.0] * len(new), Rnn
    L = _cholesky(S)
    rng = stable_rng(pack["pack"]["id"], "traits", key)
    e = [rng.gauss(0, 1) for _ in new]
    out = {}
    for i, tid in enumerate(new):
        z = mu[i] + sum(L[i][j] * e[j] for j in range(i + 1))
        out[tid] = round(clamp(mean(tid) + sd * z, 0.02, 0.98), 2)
    out.update({t: x for t, x in fixed.items() if t in out})
    return out


def profile_of(pack: dict, persona: dict) -> dict:
    """All catalogue traits of a nature (a persona dict), by trait id."""
    return {t["id"]: persona[t.get("legacy") or t["id"]] for t in catalogue(pack)}


def trait(pack: dict, p, tid: str) -> float:
    """One catalogue trait of a person (a trait with a legacy dimension is stored under that name)."""
    for t in catalogue(pack):
        if t["id"] == tid:
            return p.persona[t.get("legacy") or tid]
    raise KeyError(tid)


def profile(pack: dict, p) -> dict:
    """All catalogue traits of a person, by trait id (what only the simulation knows about them)."""
    return profile_of(pack, p.persona)


def skills(pack: dict, persona: dict, occupation: dict | None, key: str) -> dict:
    """Skills grow from personality and trade, with a stable personal knack."""
    rng = stable_rng(pack["pack"]["id"], "skills", key)
    out = {}
    for s in pack["skills"]:
        base = 0.3 + sum(w * (persona[d] - 0.5) for d, w in s.get("from", {}).items())
        base += (occupation or {}).get("skills", {}).get(s["id"], 0.0)
        out[s["id"]] = round(clamp(base + rng.gauss(0, 0.08), 0.02, 0.98), 2)
    return out


def _described(pack: dict) -> list[tuple[str, str, str]]:
    """(persona key, low word, high word) for every trait a person carries."""
    cat = catalogue(pack)
    keys = {t.get("legacy") or t["id"] for t in cat}
    out = [(t.get("legacy") or t["id"], t["low"], t["high"]) for t in cat]
    out += [(d["id"], d["low"], d["high"]) for d in pack["personality"]["dimension"]
            if not d.get("retired") and d["id"] not in keys]
    return out


def words(pack: dict, persona: dict, strong: float = 0.22) -> list[str]:
    """The descriptive words that fit: one per trait that is clearly away from ordinary."""
    out = []
    for k, low, high in _described(pack):
        if k not in persona:
            continue
        x = persona[k] - 0.5
        if abs(x) >= strong:
            out.append(("very " if abs(x) >= 0.38 else "") + (high if x > 0 else low))
    return out


def word(pack: dict, dim: str, value: float) -> str:
    for k, low, high in _described(pack):
        if k == dim:
            return high if value >= 0.5 else low
    for s in pack["skills"]:
        if s["id"] == dim:
            return ("skilled in " if value >= 0.5 else "poor at ") + s.get("noun", s["id"])
    return dim


def appeal(weights: dict, persona: dict, skill: dict) -> tuple[float, list]:
    """Score of a choice for this person, and each term's contribution (for the "why")."""
    total, terms = 0.0, []
    for k, w in weights.items():
        x = persona.get(k, skill.get(k))
        if x is None:
            continue
        c = 2 * w * (x - 0.5)
        total += c
        terms.append((c, k, x))
    return total, terms


def explain(pack: dict, terms: list, pronoun: str = "they") -> str:
    """Name the two traits that pushed hardest towards the choice actually made."""
    pos = sorted((t for t in terms if t[0] > 0.05), reverse=True)[:2]
    if not pos:
        return ""
    bits = [f"{word(pack, k, x)} ({k} {x:.2f})" for _, k, x in pos]
    return " and ".join(bits)


def rate_multiplier(weights: dict, persona: dict, skill: dict) -> float:
    """How much more (or less) often an event happens to this person than to an ordinary one."""
    total, _ = appeal(weights, persona, skill)
    return math.exp(total)


def commander(profile: dict) -> dict:
    """The battle engine's commander shape, read from a personality profile.

    skill = the martial skill; boldness = courage, pushed up by a hot temper.
    The engine thread's `military.py` reads {skill, boldness, status}.
    """
    p = profile["personality"]
    bold = clamp(0.7 * p["courage"] + 0.3 * p["temperament"])
    return {"name": profile["name"], "skill": round(profile["skills"]["martial"], 2), "boldness": round(bold, 2),
            "status": profile.get("status", "inferred"), "from": "personality"}
