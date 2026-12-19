"""Evidence engine. The model may only suggest searches; this module does the
fetching, stores every document it fetched (hash + time), and is the only
place an evidence id can come from."""
import json, math, os, re, time, urllib.error, urllib.parse, urllib.request
from collections import Counter

from .util import STORE, norm, now, read_json, sha256, write_json

from . import sources as _sources


def _registry_hosts():
    """Exactly the hosts of enabled evidence and comparison sources in bbw/data/sources.json.
    BBW_EVIDENCE_HOSTS may narrow this (never widen it)."""
    hosts = {h for s in _sources.sources() if s["role"] in ("evidence", "comparison") and s["enabled"]
             for h in s.get("hosts", [])}
    only = os.environ.get("BBW_EVIDENCE_HOSTS")
    return hosts & set(only.split(",")) if only else hosts


ALLOWED_HOSTS = _registry_hosts()
UA = "BBW-research/0.1 (private, non-commercial media analysis prototype)"
from . import policy
EVID = STORE / "evidence"
_last = {}


class NotAllowed(Exception):
    pass


def _check_url(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.netloc not in ALLOWED_HOSTS:
        raise NotAllowed(parts.netloc or url)


class _AllowlistRedirects(urllib.request.HTTPRedirectHandler):
    """Every redirect hop must stay on the allowlist (urllib follows redirects silently otherwise)."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        if not newurl.endswith("/robots.txt") and not robots_ok(newurl):
            raise NotAllowed(f"redirect target disallowed by robots.txt: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_robots = {}


def robots_ok(url):
    """Evidence hosts get the same robots.txt rule as the BBC: every agent we answer to must be allowed."""
    import urllib.robotparser
    p = urllib.parse.urlsplit(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            rp.parse(_raw_get(base + "/robots.txt")[0].decode("utf-8", "replace").splitlines())
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):        # no robots.txt: no restrictions declared
                rp.parse([])
            else:
                _robots[base] = None
                return False
        except Exception:
            _robots[base] = None             # unreadable: do not fetch
            return False
        _robots[base] = rp
    rp = _robots[base]
    return bool(rp) and all(rp.can_fetch(a, url) for a in policy.agents())


def _get(url, accept="*/*"):
    _check_url(url)
    if not robots_ok(url):
        raise NotAllowed(f"robots.txt disallows {url}")
    return _raw_get(url, accept)


def _raw_get(url, accept="*/*"):
    _check_url(url)
    host = urllib.parse.urlsplit(url).netloc
    wait = _last.get(host, 0) + 1.5 - time.time()
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    opener = urllib.request.build_opener(_AllowlistRedirects)
    with opener.open(req, timeout=30) as r:
        _check_url(r.geturl())
        data, ctype = r.read(), r.headers.get("Content-Type", "")
    _last[host] = time.time()
    return data, ctype


# What kind of source each host is, so readers can judge whether it is appropriate evidence.
_AUTH_FIXED = {
    "www.ons.gov.uk": "official statistics", "www.nomisweb.co.uk": "official statistics",
    "www.gov.uk": "government publication", "www.legislation.gov.uk": "legislation",
    "hansard.parliament.uk": "parliamentary record", "commonslibrary.parliament.uk": "parliamentary research briefing",
    "researchbriefings.files.parliament.uk": "parliamentary research briefing",
    "members-api.parliament.uk": "parliamentary record", "commonsvotes-api.parliament.uk": "parliamentary record",
    "search.electoralcommission.org.uk": "regulator records", "en.wikipedia.org": "encyclopedia (background only)",
    "api.gdeltproject.org": "other outlets' headlines (coverage only)",
}
AUTHORITY = {**_AUTH_FIXED, **{h: s["authority"] for s in _sources.sources() if s.get("authority") for h in s.get("hosts", [])}}


def store_doc(url, title, text, kind, raw=None, doc_date=None):
    text = text.strip()
    eid = "e" + sha256(url + "\n" + text)[:10]
    host = urllib.parse.urlsplit(url).netloc
    meta = {"id": eid, "url": url, "title": title, "kind": kind, "sha256": sha256(text),
            "fetched_at": now(), "chars": len(text), "doc_date": doc_date,
            "authority": AUTHORITY.get(host, "unclassified")}
    d = EVID / eid
    if not (d / "meta.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        (d / "text.txt").write_text(text)
        write_json(d / "meta.json", meta)
    return read_json(d / "meta.json")


def load_doc(eid):
    d = EVID / eid
    meta = read_json(d / "meta.json")
    text = (d / "text.txt").read_text()
    if sha256(text) != meta["sha256"]:
        raise ValueError(f"evidence {eid} hash mismatch")
    return meta, text


# ---- tools the Researcher and Skeptic may request -------------------------

def wikipedia(query, n=2):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query,
                                "srlimit": n, "format": "json"})
    hits = json.loads(_get("https://en.wikipedia.org/w/api.php?" + q)[0])["query"]["search"]
    docs = []
    for h in hits:
        q2 = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1,
                                     "titles": h["title"], "format": "json", "redirects": 1})
        pages = json.loads(_get("https://en.wikipedia.org/w/api.php?" + q2)[0])["query"]["pages"]
        for p in pages.values():
            url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_"))
            docs.append(store_doc(url, p["title"] + " (Wikipedia, background only)",
                                  p.get("extract", ""), "background"))
    return docs


def gdelt(query, n=15):
    """Other outlets' coverage: titles, outlets, dates and links only."""
    q = urllib.parse.urlencode({"query": f"{query} sourcecountry:UK", "mode": "artlist",
                                "format": "json", "maxrecords": n, "sort": "datedesc",
                                "timespan": "2weeks"})
    url = "https://api.gdeltproject.org/api/v2/doc/doc?" + q
    raw = _get(url)[0].decode("utf-8", "replace")
    try:
        arts = json.loads(raw).get("articles", [])
    except json.JSONDecodeError:
        return []
    lines = [f"{a.get('seendate','')[:8]} | {a.get('domain','')} | {a.get('title','')} | {a.get('url','')}"
             for a in arts]
    if not lines:
        return []
    return [store_doc(url, f"Other UK coverage for '{query}' (GDELT headlines)", "\n".join(lines), "coverage")]


def commons_library(query, n=2):
    import trafilatura
    q = urllib.parse.urlencode({"s": query})
    html = _get("https://commonslibrary.parliament.uk/?" + q)[0].decode("utf-8", "replace")
    links = []
    for m in re.finditer(r'href="(https://commonslibrary\.parliament\.uk/research-briefings/[^"#?]+)"', html):
        if m.group(1) not in links:
            links.append(m.group(1))
    docs = []
    for link in links[:n]:
        page = _get(link)[0].decode("utf-8", "replace")
        out = trafilatura.extract(page, output_format="json", with_metadata=True, url=link)
        if out:
            j = json.loads(out)
            docs.append(store_doc(link, (j.get("title") or link) + " (House of Commons Library)",
                                  j.get("text", ""), "primary", doc_date=j.get("date")))
    return docs


def fetch_url(url):
    """A specific allowlisted page (a primary document the model knows the address of)."""
    import trafilatura
    data, ctype = _get(url)
    if "json" in ctype or "csv" in ctype or "text/plain" in ctype:
        text = data.decode("utf-8", "replace")
        title = url
    else:
        out = trafilatura.extract(data.decode("utf-8", "replace"), output_format="json",
                                  with_metadata=True, url=url)
        if not out:
            return []
        j = json.loads(out)
        text, title = j.get("text", ""), j.get("title") or url
        return [store_doc(url, title, text, "primary", doc_date=j.get("date"))]
    return [store_doc(url, title, text, "primary")]


def site_search(source, query, n=2):
    """Search a registry source with its own search page; fetch the top results on the same host."""
    sr = source["search"]
    url = sr["url"].replace("{q}", urllib.parse.quote_plus(query))
    host = urllib.parse.urlsplit(url).netloc
    html = _get(url)[0].decode("utf-8", "replace")
    links = []
    for m in re.finditer(r'href="([^"#?]+)"', html):
        u = urllib.parse.urljoin(url, m.group(1))
        if urllib.parse.urlsplit(u).netloc == host and re.search(sr["result"], urllib.parse.urlsplit(u).path) \
                and u not in links and u.rstrip("/") != url.split("?")[0].rstrip("/"):
            links.append(u)
    docs = []
    for u in links[:n]:
        docs += fetch_url(u)
    return docs


TOOLS = {"wikipedia": wikipedia, "gdelt": gdelt, "commons_library": commons_library, "fetch_url": fetch_url}
for _s in _sources.sources():
    if _s["role"] == "evidence" and _s["enabled"] and _s.get("search"):
        TOOLS[f"search:{_s['id']}"] = (lambda q, _s=_s: site_search(_s, q))


def tools_block(category, nations):
    """The tools and hosts the Researcher may use for this story, from the registry."""
    rel = [s for s in _sources.sources() if s["role"] == "evidence" and s["enabled"]
           and (not s["categories"] or category in s["categories"])
           and ("uk" in s["areas"] or set(s["areas"]) & set(nations))]
    lines = ["- commons_library: House of Commons Library briefings (query text)",
             "- wikipedia: background only, never decisive for a contested fact (query text)",
             "- gdelt: other UK outlets' headlines on the same story (query text, 2-5 words)"]
    lines += [f"- search:{s['id']}: search {s['name']} ({s['authority']}) (query text)" for s in rel if s.get("search")]
    hosts = sorted({h for s in rel for h in s.get("hosts", [])} & ALLOWED_HOSTS)
    lines.append("- fetch_url: a specific page you know the address of, on one of: " + ", ".join(hosts) + " (url)")
    return "\n".join(lines)


def run_queries(queries, log):
    """queries: [{"tool":..., "query" or "url":...}]. Returns evidence metas."""
    out = {}
    for q in queries[:8]:
        fn = TOOLS.get(q.get("tool"))
        if not fn:
            log(f"unknown tool {q.get('tool')}")
            continue
        arg = q.get("url") if q.get("tool") == "fetch_url" else q.get("query", "")
        try:
            for d in fn(arg):
                if d["chars"] > 0:
                    out[d["id"]] = d
        except NotAllowed as e:
            log(f"refused (host not allowlisted): {e}")
        except Exception as e:
            log(f"{q.get('tool')} failed: {type(e).__name__}: {e}")
    return list(out.values())


# ---- passage ranking so small models see only relevant paragraphs ---------

def passages(eid, query, k=4, width=600):
    meta, text = load_doc(eid)
    paras = [p.strip() for p in re.split(r"\n+", text) if len(p.strip()) > 40]
    chunks = []
    for p in paras:
        while len(p) > width:
            cut = p.rfind(". ", 0, width)
            cut = cut + 1 if cut > 100 else width
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            chunks.append(p)
    qt = Counter(w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2)
    df = Counter()
    toks = [set(re.findall(r"[a-z0-9]+", c.lower())) for c in chunks]
    for t in toks:
        df.update(t)
    N = max(len(chunks), 1)
    scored = sorted(((sum(math.log(1 + N / (1 + df[w])) for w in qt if w in t), i)
                     for i, t in enumerate(toks)), reverse=True)
    return meta, [chunks[i] for s, i in scored[:k] if s > 0]


def snippet_ok(eid, snippet):
    try:
        _, text = load_doc(eid)
    except FileNotFoundError:
        return False
    return len(norm(snippet)) >= 12 and norm(snippet) in norm(text)
