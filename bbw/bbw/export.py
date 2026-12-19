"""Public article API: the newsroom writes JSON files, the website only reads them.

site/api/articles.json          index (newest first)
site/api/articles/<id>.json     one article, public-safe (excerpts clipped, never the full original)
site/api/own-goals.json         BBW's own changes of mind
site/api/fairness.json          problems / credits / overturned, across everything published
"""
import json
from pathlib import Path

from . import gates
from .ingest import load
from .research import load_doc
from .util import norm, now, read_json, write_json

EXCERPT_WORDS = 25


def clip(t, n=EXCERPT_WORDS):
    w = norm(t or "").split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def article_json(st, rev, revisions, demo=False):
    meta, _, _ = load(st["story_id"], st["version"])
    doc, findings = st["doc"], st.get("findings", [])
    total = sum(len(s["text"].split()) for s in doc["sentences"]) or 1
    budget = int(total * gates.MAX_SHARE)
    order = sorted(findings, key=lambda f: (f.get("polarity") == "credit", f.get("severity") != "significant"))
    shown = {}
    for f in order:
        n = min(gates.MAX_QUOTE_WORDS, EXCERPT_WORDS, len((f.get("excerpt") or "").split()), max(budget, 0))
        if n >= 2:
            shown[f["id"]] = clip(f["excerpt"], n)
            budget -= n
    ev_ids = {e["doc"] for e in st.get("evidence", [])} | {e["doc"] for f in findings for e in f.get("evidence", [])}
    evidence = []
    for eid in sorted(ev_ids):
        try:
            m = load_doc(eid)[0]
        except Exception:
            continue
        uses = [{"claim": e["claim"], "label": e.get("label"), "snippet": clip(e["snippet"], 40), "note": e.get("note")}
                for e in st.get("evidence", []) if e["doc"] == eid]
        evidence.append({**{k: m[k] for k in ("id", "url", "title", "kind", "fetched_at")}, "sha256": m["sha256"][:16],
                         "authority": m.get("authority", "unclassified"), "doc_date": m.get("doc_date"), "uses": uses})
    rc = st.get("rewrite_checked") or {}
    c = doc["counts"]
    types, labels = {}, {}
    for cl in st.get("claims", []):
        types[cl.get("type")] = types.get(cl.get("type"), 0) + 1
    for f in findings:
        if f.get("assessment") == "evidence" and f.get("label"):
            labels[f["label"]] = labels.get(f["label"], 0) + 1
    words = sum(len(s["text"].split()) for s in rc.get("sentences", []))
    return {
        "id": st["story_id"], "rev": rev, "revisions": revisions, "demo": demo,
        "section": st.get("section", "uk"), "status": st.get("status"), "published_at": now(),
        "read_minutes": max(1, round((words + 120 * len(findings)) / 220)),
        "original": {"headline": doc["headline"]["text"], "url": meta["url"],
                     "first_archived": meta["versions"][0]["fetched_at"], "versions_seen": len(meta["versions"]),
                     "analysed_version": st["version"], "source": meta["versions"][-1]["source"]},
        "bbw": {"headline": (rc.get("headline") or {}).get("text"),
                "sentences": [{"text": s["text"], "from": s.get("from", [])} for s in rc.get("sentences", [])],
                "changes": [{"finding": x.get("finding"), "original": clip(x.get("original"), 20), "bbw": x.get("bbw"), "why": x.get("why")}
                            for x in rc.get("changes", [])],
                "uncertain": rc.get("uncertain", [])},
        "claims": [{"id": cl["id"], "text": cl.get("text"), "type": cl.get("type"), "attributed_to": cl.get("attributed_to"),
                    "sentences": cl.get("sentences", []), "grounded": bool(cl.get("grounded")),
                    "ground_problem": cl.get("ground_problem")}
                   for cl in st.get("claims", [])],
        "coverage": st.get("coverage") or {"worthy": 0, "with_evidence": 0},
        "findings": [{"id": f["id"], "assessment": f.get("assessment"), "polarity": f.get("polarity"),
                      "excerpt": shown.get(f["id"]), "finding": f.get("finding"), "suggested": f.get("suggested"),
                      "label": f.get("label"), "severity": f.get("severity"), "confidence": f.get("confidence"),
                      "basis": "evidence" if f.get("evidence") else ("interpretation" if f.get("assessment") == "framing" else "text"),
                      "uncertain": f.get("uncertain"), "evidence": [e["doc"] for e in f.get("evidence", [])],
                      "skeptic": {k: (f.get("skeptic") or {}).get(k) for k in ("verdict", "argument", "note", "article_excerpt")} |
                                 {"counter_evidence": [e["doc"] for e in (f.get("skeptic") or {}).get("counter_evidence") or []]}}
                     for f in findings],
        "overruled": [{"assessment": f.get("assessment"), "finding": f.get("finding"),
                       "argument": (f.get("skeptic") or {}).get("argument"),
                       "basis": ("evidence " + ", ".join(e["doc"] for e in (f.get("skeptic") or {}).get("counter_evidence") or []))
                       if (f.get("skeptic") or {}).get("counter_evidence") else
                       ("article text: " + clip((f.get("skeptic") or {}).get("article_excerpt"), 20)),
                       "judge": (f.get("skeptic") or {}).get("judge")} for f in st.get("overruled", [])],
        "measurements": {"sentences": c["sentences"], "with_quotes": c["with_quotes"], "attributed": c["attributed"],
                         "unattributed_with_numbers": c["unattributed_with_numbers"], "loaded_hits": c["loaded_hits"],
                         "speculative": c["speculative"], "claims_by_type": types, "checks_by_result": labels,
                         "problems": sum(f.get("polarity") != "credit" for f in findings),
                         "credits": sum(f.get("polarity") == "credit" for f in findings),
                         "overturned": len(st.get("overruled", []))},
        "evidence": evidence,
        "audit": {"models": sorted({x.get("backend", "?") for x in st.get("calls", [])}),
                  "log": st.get("log", []),
                  "rejected": len(st.get("rejected", [])) + len(st.get("rewrite_rejected", [])),
                  "rejected_reasons": sorted({r["gate"].split(":")[0] for r in st.get("rejected", [])} |
                                             {x.split(":")[0] for r in st.get("rewrite_rejected", []) for x in r["reasons"]})},
    }


def write_article(site: Path, art):
    api = site / "api"
    write_json(api / "articles" / f"{art['id']}.json", art)
    idx_p = api / "articles.json"
    idx = [a for a in (read_json(idx_p) if idx_p.exists() else []) if a["id"] != art["id"]]
    idx.insert(0, {k: art[k] for k in ("id", "rev", "demo", "section", "status", "published_at", "read_minutes")} |
               {"original_headline": art["original"]["headline"], "bbw_headline": art["bbw"]["headline"],
                "problems": art["measurements"]["problems"], "credits": art["measurements"]["credits"],
                "overturned": art["measurements"]["overturned"],
                "lead": (art["bbw"]["sentences"][0]["text"] if art["bbw"]["sentences"] else "")})
    write_json(idx_p, idx)
    write_json(api / "fairness.json", {
        "articles": len(idx), "problems": sum(a["problems"] for a in idx), "credits": sum(a["credits"] for a in idx),
        "overturned": sum(a["overturned"] for a in idx), "updated": now()})
