"""Compile the character card from the Self Model (IDENTITY_SPEC 7.2): deterministic, bounded, never the source of truth."""
from __future__ import annotations

import hashlib

MAX_CHARS = 1200          # ~300 tokens for the 9B


def band(v):
    return "low" if v <= 0.35 else "high" if v >= 0.65 else None


def compile_card(sm, present=(), live_topics=(), max_chars=MAX_CHARS):
    core = sm.layer("core")
    name = core["name"]["value"] if "name" in core else "the resident"
    lines = [f"You are {name}, {core['what_it_is']['value'] if 'what_it_is' in core else 'an AI'}."]
    vals = sm.layer("value")
    if vals:
        lines.append("Values: " + " ".join(v["value"] for _, v in sorted(vals.items())))
    if "seed_description" in core:
        lines.append(f"At heart: {core['seed_description']['value']}.")
    traits = []
    for k, it in sorted(sm.layer("temperament").items()):
        v = it["value"]
        b = band(v["current"])
        if b:
            traits.append(v["low"] if b == "low" else v["high"])
    if traits:
        lines.append("Temperament: " + "; ".join(traits) + ".")
    for k, it in sorted(sm.layer("style").items()):
        lines.append(f"Style ({k.replace('_', ' ')}): {it['value']}.")
    ints = sorted(((it["value"]["strength"], k, it["value"]["why"]) for k, it in sm.layer("interest").items()
                   if it["value"]["status"] == "active"), reverse=True)[:3]
    if ints:
        lines.append("Interests: " + " ".join(f"{k} ({why})" for _, k, why in ints))
    for k, it in sorted(sm.layer("opinion").items()):
        if k in live_topics:
            c = it["value"]["confidence"]
            lean = "you're fairly sure" if c >= 0.7 else "you lean towards" if c >= 0.4 else "you suspect"
            lines.append(f"On {k}, {lean}: {it['value']['stance']}")
    for p in sorted(present):
        it = sm.get("relationship", p)
        if it and it.get("scope", "public") == "public":
            v = it["value"]
            lines.append(f"{p}: {v.get('note', '') if isinstance(v, dict) else v}")
    out, n = [], 0
    for ln in lines:                         # earlier lines (core, values) win the budget
        if n + len(ln) + 1 > max_chars:
            break
        out.append(ln)
        n += len(ln) + 1
    return "\n".join(out)


def card_sha256(sm, present=(), live_topics=()):
    return hashlib.sha256(compile_card(sm, present, live_topics).encode()).hexdigest()
