"""Discovery (RSS) and permitted article retrieval, with a private archive.

Rules: identify honestly, check robots.txt for every user agent that describes
this fetcher, fetch slowly, keep originals private, track revisions.
"""
import os, time, urllib.parse, urllib.robotparser, urllib.request
import xml.etree.ElementTree as ET

from .util import STORE, article_id, now, read_json, sha256, write_json

USER_AGENT = os.environ.get(
    "BBW_USER_AGENT",
    "BBW-research/0.1 (private, non-commercial media analysis prototype)",
)
# When the fetch is made from a Claude session, the rules for Claude's agents
# apply too; we never use another name to get around them.
# User decision 2026-12-19: fetches the user asks for (benchmark collection, a pilot run)
# answer to BBW-research and Claude-User; the autonomous scout and monitor also answer to
# ClaudeBot (it runs unattended, like a crawler). See docs/METHOD.md, Fetching.
AGENTS_AUTONOMOUS = ["Claude-User", "ClaudeBot"]
AGENTS_USER_REQUESTED = ["Claude-User"]
EXTRA_AGENTS = [a for a in os.environ.get("BBW_ALSO_RESPECT", ",".join(AGENTS_AUTONOMOUS)).split(",") if a]


def user_requested():
    """Call once at the start of a fetch the user explicitly asked for."""
    global EXTRA_AGENTS
    EXTRA_AGENTS = list(AGENTS_USER_REQUESTED)
MIN_INTERVAL = float(os.environ.get("BBW_MIN_INTERVAL", "10"))
UK_FEED = "https://feeds.bbci.co.uk/news/uk/rss.xml"

_last = {}
_robots = {}


class NotPermitted(Exception):
    pass


SOURCE_HOSTS = set(os.environ.get("BBW_SOURCE_HOSTS", "feeds.bbci.co.uk,www.bbc.co.uk,www.bbc.com").split(","))


class _GuardedRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect may only go to another source host, and only where robots.txt allows us."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = urllib.parse.urlsplit(newurl).netloc
        if host not in SOURCE_HOSTS:
            raise NotPermitted(f"redirect to {host} refused")
        if not newurl.endswith("/robots.txt"):
            ok, detail = robots_check(newurl)
            if not ok:
                raise NotPermitted(f"redirect target disallowed by robots.txt: {detail}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(url: str) -> bytes:
    host = urllib.parse.urlsplit(url).netloc
    if host not in SOURCE_HOSTS:
        raise NotPermitted(f"{host} is not a source host")
    wait = _last.get(host, 0) + MIN_INTERVAL - time.time()
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.build_opener(_GuardedRedirects).open(req, timeout=30) as r:
        data = r.read()
    _last[host] = time.time()
    return data


def robots_check(url: str):
    """Return (allowed, detail). Every agent we answer to must be allowed."""
    parts = urllib.parse.urlsplit(url)
    base = f"{parts.scheme}://{parts.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            rp.parse(_get(base + "/robots.txt").decode("utf-8", "replace").splitlines())
        except Exception as e:  # unreachable robots.txt: do not fetch
            return False, {"error": f"robots.txt unreadable: {e}"}
        _robots[base] = rp
    rp = _robots[base]
    detail = {a: rp.can_fetch(a, url) for a in [USER_AGENT.split("/")[0]] + EXTRA_AGENTS}
    return all(detail.values()), detail


def discover(feed_url: str = UK_FEED, limit: int = 20):
    ok, detail = robots_check(feed_url)
    if not ok:
        raise NotPermitted(f"robots.txt disallows {feed_url}: {detail}")
    root = ET.fromstring(_get(feed_url))
    items = []
    for it in root.iter("item"):
        items.append({
            "title": (it.findtext("title") or "").strip(),
            "summary": (it.findtext("description") or "").strip(),
            "url": (it.findtext("link") or "").strip().split("?")[0].split("#")[0],
            "published": (it.findtext("pubDate") or "").strip(),
            "feed": feed_url,
        })
    return items[:limit]


def is_uk_news_article(url: str) -> bool:
    p = urllib.parse.urlsplit(url).path
    return "/news/articles/" in p or "/news/uk-" in p


def _store_version(aid, meta, text, raw, source):
    adir = STORE / "articles" / aid
    meta_path = adir / "meta.json"
    old = read_json(meta_path) if meta_path.exists() else {**meta, "versions": []}
    h = sha256(text)
    if old["versions"] and old["versions"][-1]["sha256"] == h:
        old["versions"][-1]["last_seen"] = now()
        write_json(meta_path, old)
        return old, False
    n = len(old["versions"]) + 1
    (adir).mkdir(parents=True, exist_ok=True)
    (adir / f"v{n}.txt").write_text(text)
    if raw is not None:
        (adir / f"v{n}.raw").write_bytes(raw)
    old["versions"].append({"n": n, "sha256": h, "fetched_at": now(), "last_seen": now(),
                            "source": source, "headline": meta.get("headline", "")})
    old.update({k: v for k, v in meta.items() if k != "versions"})
    write_json(meta_path, old)
    return old, True


def fetch_article(url: str, rss_item=None):
    """Fetch a permitted article page and archive it (new version if changed)."""
    ok, detail = robots_check(url)
    if not ok:
        raise NotPermitted(f"robots.txt disallows {url} for {detail}")
    raw = _get(url)
    import trafilatura  # Apache-2.0
    import json as _json
    out = trafilatura.extract(raw.decode("utf-8", "replace"), output_format="json",
                              with_metadata=True, include_comments=False, url=url)
    if not out:
        raise ValueError("no article text extracted")
    doc = _json.loads(out)
    meta = {"url": url, "headline": doc.get("title") or "", "author": doc.get("author"),
            "date": doc.get("date"), "standfirst": (rss_item or {}).get("summary", ""),
            "rss": rss_item, "robots": detail,
            "source_id": (rss_item or {}).get("source_id"), "areas": (rss_item or {}).get("areas") or []}
    return _store_version(article_id(url), meta, doc["text"], raw, "fetch")


def add_manual(url: str, headline: str, text: str, standfirst: str = "", source_id=None, areas=()):
    """Archive article text supplied by the user (who read it), when fetching is not permitted."""
    meta = {"url": url, "headline": headline, "standfirst": standfirst, "source_id": source_id, "areas": list(areas)}
    return _store_version(article_id(url), meta, text, None, "user-supplied")


def load(aid: str, version: int = 0):
    adir = STORE / "articles" / aid
    meta = read_json(adir / "meta.json")
    v = meta["versions"][version - 1] if version else meta["versions"][-1]
    text = (adir / f"v{v['n']}.txt").read_text()
    if sha256(text) != v["sha256"]:
        raise ValueError(f"archive hash mismatch for {aid} v{v['n']}")
    return meta, v, text
