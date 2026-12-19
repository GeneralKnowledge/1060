"""The published side of BBW, read from the newsroom's public JSON exports.

The API never reads the newsroom's database, original texts, prompts or unpublished evidence:
only the files the newsroom already publishes (api/*.json). Files are re-read when they
change, so a newsroom correction reaches the website and the app at the same time.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path


class Publication:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._cache: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def _load(self, rel: str, default=None):
        p = self.root / rel
        try:
            m = p.stat().st_mtime
        except FileNotFoundError:
            return default
        with self._lock:
            hit = self._cache.get(rel)
            if hit and hit[0] == m:
                return hit[1]
            data = json.loads(p.read_text())
            self._cache[rel] = (m, data)
            return data

    # --- registry -------------------------------------------------------------------------
    def registry(self) -> dict:
        return self._load("registry.json", {"categories": [], "areas": [], "sources": []})

    def categories(self) -> list:
        return self.registry().get("categories", [])

    def areas(self) -> list:
        return self.registry().get("areas", [])

    def sources(self) -> list:
        return self.registry().get("sources", [])

    def area_ids_under(self, aid: str) -> set[str]:
        """An area and everything inside it (a nation includes its regions). "uk" means stories
        filed as UK-wide, not every story in the UK."""
        out = {aid}
        if aid == "uk":
            return out
        grew = True
        while grew:
            grew = False
            for a in self.areas():
                if a.get("parent") in out and a["id"] not in out:
                    out.add(a["id"])
                    grew = True
        return out

    # --- stories ----------------------------------------------------------------------------
    def stories(self) -> list:
        return self._load("stories.json", [])

    def article(self, aid: str) -> dict | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", aid or ""):
            return None
        return self._load(f"articles/{aid}.json")

    def article_summaries(self) -> dict:
        return {a["id"]: a for a in self._load("articles.json", [])}

    def story(self, sid: str) -> dict | None:
        art = self.article(sid)
        if art:
            return {"kind": "analysis", **art}
        for s in self.stories():
            if s.get("id") == sid:
                return {"kind": "story", **s}
        return None

    def claim(self, sid: str, rev: int, claim_id: str) -> dict | None:
        """The claim as it stood in revision `rev`. Exports carry the current revision's claims;
        older revisions are recorded in `revisions`, and claim ids are stable within one."""
        art = self.article(sid)
        if not art:
            return None
        if rev not in {r.get("rev") for r in art.get("revisions", [])} and rev != art.get("rev"):
            return None
        for c in art.get("claims", []):
            if c.get("id") == claim_id:
                return c
        return None

    def feed(self, category=None, area=None, source=None, status=None, since=None, include_queue=True):
        summaries = self.article_summaries()
        areas = self.area_ids_under(area) if area else None
        out = []
        for s in self.stories():
            if not include_queue and s.get("audit_status") not in ("published", "insufficient_evidence"):
                continue
            cats = [s.get("primary_category")] + list(s.get("categories") or [])
            if category and category not in cats:
                continue
            if areas and not (set(s.get("areas") or []) & areas):
                continue
            if source and (s.get("source") or {}).get("id") != source:
                continue
            if status and s.get("audit_status") != status:
                continue
            when = (summaries.get(s.get("article") or "", {}) or {}).get("published_at") or s.get("first_seen") or ""
            if since and when[:10] < since:
                continue
            item = dict(s)
            summ = summaries.get(s.get("article") or "")
            if summ:
                item["analysis"] = {k: summ.get(k) for k in ("rev", "published_at", "read_minutes", "bbw", "status") if k in summ}
            item["sort_time"] = when
            out.append(item)
        out.sort(key=lambda x: x["sort_time"], reverse=True)
        return out

    # --- investigations ------------------------------------------------------------------------
    def investigations(self) -> list:
        return self._load("investigations.json", [])

    def investigation(self, iid: str) -> dict | None:
        return next((i for i in self.investigations() if i.get("id") == iid), None)

    # --- search -----------------------------------------------------------------------------
    def search(self, q: str, limit: int = 20) -> list:
        terms = [t for t in re.findall(r"[a-z0-9']+", q.lower()) if len(t) > 1]
        if not terms:
            return []
        hits = []

        def score(text: str) -> int:
            t = text.lower()
            return sum(t.count(w) for w in terms) if all(w in t for w in terms) else 0

        for s in self.stories():
            sc = score(s.get("headline", "")) * 3
            art = self.article(s.get("article") or "") if s.get("article") else None
            matched_claims = []
            if art:
                h = (art.get("bbw") or {}).get("headline", "")
                sc += score(h) * 2
                for c in art.get("claims", []):
                    cs = score(c.get("text", ""))
                    if cs:
                        matched_claims.append({"id": c["id"], "text": c["text"]})
                        sc += cs
            if sc:
                hits.append({"type": "story", "id": s["id"], "headline": s.get("headline"), "audit_status": s.get("audit_status"),
                             "demo": s.get("demo", False), "claims": matched_claims[:3], "score": sc})
        for i in self.investigations():
            sc = score(i.get("title", "") + " " + i.get("question", "")) * 2
            if sc:
                hits.append({"type": "investigation", "id": i["id"], "title": i.get("title"), "demo": i.get("demo", False), "score": sc})
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:limit]
