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
    """A personality for a generated person. Children lean towards their parents' mean."""
    rng = stable_rng(pack["pack"]["id"], "personality", key)
    sd = pack["personality"].get("spread", 0.18)
    out = {}
    for d in pack["personality"]["dimension"]:
        k = d["id"]
        mean = 0.5
        if parents:
            mean = 0.5 + pack["personality"].get("heritability", 0.4) * (sum(p[k] for p in parents) / len(parents) - 0.5)
        out[k] = round(clamp(rng.gauss(mean, sd), 0.02, 0.98), 2)
    out.update(fixed or {})
    return out


def skills(pack: dict, persona: dict, occupation: dict | None, key: str) -> dict:
    """Skills grow from personality and trade, with a stable personal knack."""
    rng = stable_rng(pack["pack"]["id"], "skills", key)
    out = {}
    for s in pack["skills"]:
        base = 0.3 + sum(w * (persona[d] - 0.5) for d, w in s.get("from", {}).items())
        base += (occupation or {}).get("skills", {}).get(s["id"], 0.0)
        out[s["id"]] = round(clamp(base + rng.gauss(0, 0.08), 0.02, 0.98), 2)
    return out


def words(pack: dict, persona: dict, strong: float = 0.22) -> list[str]:
    """The descriptive words that fit: one per dimension that is clearly away from ordinary."""
    out = []
    for d in pack["personality"]["dimension"]:
        x = persona[d["id"]] - 0.5
        if abs(x) >= strong:
            out.append(("very " if abs(x) >= 0.38 else "") + (d["high"] if x > 0 else d["low"]))
    return out


def word(pack: dict, dim: str, value: float) -> str:
    for d in pack["personality"]["dimension"]:
        if d["id"] == dim:
            return d["high"] if value >= 0.5 else d["low"]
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
