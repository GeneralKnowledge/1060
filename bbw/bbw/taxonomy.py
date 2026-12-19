"""Category and geography registries, and the checks on a story's classification.

Categories organise coverage (12 subjects, each with subtopics). Geography is
separate: UK-wide, the four nations, regions, and free-text places. A story has
one primary category, up to three secondary ones, and any number of areas.
Nothing here is hard-coded elsewhere: the Reader prompt, the export and the
website all read bbw/data/categories.json and bbw/data/geography.json.
"""
import json, re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MAX_SECONDARY = 3


@lru_cache
def categories():
    return json.loads((DATA / "categories.json").read_text())["categories"]


@lru_cache
def areas():
    return json.loads((DATA / "geography.json").read_text())["areas"]


def category_ids():
    return [c["id"] for c in categories()]


def subtopic_ids():
    return {s["id"] for c in categories() for s in c["children"]}


def area(aid):
    return next((a for a in areas() if a["id"] == aid), None)


def nation_of(aid):
    a = area(aid)
    while a and a["kind"] == "region":
        a = area(a["parent"])
    return a["id"] if a else None


def prompt_block():
    """The registry as the Reader sees it."""
    cats = "\n".join(f"- {c['id']}: {c['name']} ({c['description']}) subtopics: "
                     + ", ".join(s["id"] for s in c["children"]) for c in categories())
    geo = ", ".join(a["id"] for a in areas())
    return f"CATEGORIES:\n{cats}\nAREAS: {geo}"


def _hits(text, words):
    t = re.sub(r"['’]s\b", "", text.lower())
    t = " " + re.sub(r"[^a-z0-9&'\- ]", " ", t) + " "
    return sum(t.count(f" {w} ") for w in words)


def keyword_guess(text):
    """Deterministic fallback when the model's category is unusable: most keyword hits wins."""
    best = max(categories(), key=lambda c: sum(_hits(text, s["keywords"]) for s in c["children"]))
    score = sum(_hits(text, s["keywords"]) for s in best["children"])
    return best["id"] if score else "society"


def area_supported(aid, text):
    """An area must be named in the article: itself, a keyword (city, legislature, adjective),
    or one of its regions. A region also needs its own name or keyword."""
    a = area(aid)
    if not a:
        return False
    if _hits(text, a.get("keywords", [])):
        return True
    return any(_hits(text, c.get("keywords", [])) for c in areas() if c["parent"] == aid and c["kind"] == "region")


def detected_nations(text):
    return [a["id"] for a in areas() if a["kind"] == "nation" and _hits(text, a.get("keywords", []))]


def classify(out, text, default_areas=()):
    """Validate the Reader's classification against the registries and the article.
    Returns (classification, problems). Problems are logged, never published silently."""
    problems = []
    cats = set(category_ids())
    primary = out.get("primary_category")
    if primary not in cats:
        problems.append(f"primary category {primary!r} not in registry; keyword fallback used")
        primary = keyword_guess(text)
    secondary = []
    for c in out.get("secondary_categories") or []:
        if c in cats and c != primary and c not in secondary:
            secondary.append(c)
        elif c not in cats:
            problems.append(f"secondary category {c!r} not in registry; dropped")
    secondary = secondary[:MAX_SECONDARY]
    subs = [s for s in out.get("subtopics") or [] if s in subtopic_ids()
            and s.split("/")[0] in [primary] + secondary]
    known = {a["id"] for a in areas()}
    geo = []
    for a in default_areas:                    # the feed's own area (e.g. BBC Scotland) is evidence enough
        if a in known and a not in geo:
            geo.append(a)
    for a in out.get("areas") or []:
        if a not in known:
            problems.append(f"area {a!r} not in registry; dropped")
        elif a in geo:
            continue
        elif area_supported(a, text):
            geo.append(a)
        else:
            problems.append(f"area {a!r} not supported by the article text; dropped")
    if not geo or geo == ["uk"]:
        found = detected_nations(text)
        if found and not default_areas:
            problems.append(f"areas from article keywords: {', '.join(found)}")
            geo = [g for g in geo if g != "uk"] + found
    places = []
    low = text.lower()
    for p in out.get("places") or []:
        if isinstance(p, str) and p.strip() and p.strip().lower() in low:
            places.append(p.strip())
        else:
            problems.append(f"place {p!r} is not in the article; dropped")
    if not geo:
        geo = ["uk"]
    nations = sorted({n for n in (nation_of(a) for a in geo) if n and n != "uk"})
    return {"primary_category": primary, "secondary_categories": secondary, "subtopics": subs,
            "areas": geo, "nations": nations or ["uk"], "places": places[:6]}, problems
