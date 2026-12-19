"""Source registry: who BBW reads, what it may do with each source, and where a
story came from. Every story keeps its source id; the website shows the permissions."""
import json, urllib.parse
from functools import lru_cache

from .taxonomy import DATA


@lru_cache
def sources():
    return json.loads((DATA / "sources.json").read_text())["sources"]


def get(sid):
    return next((s for s in sources() if s["id"] == sid), None)


def audited(enabled_only=True):
    return [s for s in sources() if s["role"] == "audited" and (s["enabled"] or not enabled_only)]


def for_category(cat, role="evidence"):
    return [s for s in sources() if s["role"] == role and (not s["categories"] or cat in s["categories"])]


def is_article(source, url):
    path = urllib.parse.urlsplit(url).path
    return any(p in path for p in source.get("article_paths", [])) and path.rstrip("/").count("/") >= 2
