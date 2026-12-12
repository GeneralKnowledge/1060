"""Import a resident-sim identity (sharedchat Identity.to_json: 4 traits, keyword-count interests, one-line opinions)
as seed items with method "imported". This is the explicit migration path from the old format; nothing reads the
old JSON implicitly."""
from __future__ import annotations

from .dims import CONFIGURATIONS, seed_items
from .runtime import subject_ok

MAP = {"talkativeness": ("sociability", lambda x: x * 0.5), "cheekiness": ("playfulness", lambda x: x),
       "warmth": ("empathy", lambda x: x), "curiosity": ("openness", lambda x: x)}


def import_resident(old: dict, handle: str, t_ms: int, ref="sharedchat/identity.json", base="thoughtful_human"):
    seed = seed_items(base, handle, t_ms, seed_ref=ref)
    prov = {"sources": [{"type": "import", "ref": ref}], "created_at_ms": t_ms, "app": "entity", "device": "cloud",
            "method": "imported"}
    for s in seed:
        if s["layer"] == "temperament":
            for old_k, (new_k, f) in MAP.items():
                if s["key"] == new_k and old_k in old.get("traits", {}):
                    x = round(min(s["value"]["hi"], max(s["value"]["lo"], f(old["traits"][old_k]))), 4)
                    s["value"] = dict(s["value"], current=x)
                    s["provenance"], s["why"] = prov, f"imported {old_k}"
    dropped = []
    for k, n in sorted(old.get("interests", {}).items()):
        if not subject_ok(k):
            dropped.append(k)
            continue
        seed.append({"layer": "interest", "key": k, "locked": False, "provenance": prov, "why": "imported interest",
                     "value": {"strength": round(min(0.25, 0.05 * n), 4), "status": "budding",
                               "why": f"came up {n} times in the old resident sim"}})
    for k, o in sorted(old.get("opinions", {}).items()):
        if subject_ok(k):
            seed.append({"layer": "opinion", "key": k, "locked": False, "provenance": prov, "why": "imported opinion",
                         "value": {"stance": o["text"][:400], "reasons": ["imported from the resident sim, unreviewed"],
                                   "confidence": 0.3}})
    return seed, dropped


assert "thoughtful_human" in CONFIGURATIONS
