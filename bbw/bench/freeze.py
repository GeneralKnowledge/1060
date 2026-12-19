"""Freeze the benchmark's inputs on the laptop. Article texts and evidence stay in
cases/private/ (git-ignored; the repo is public). Only case files with URL, headline,
text hash and gold labels are committed.

  python bench/freeze.py collect [PER_FEED]        BBC candidates from every registered feed (robots.txt respected)
  python bench/freeze.py list                       candidates: id, feed, words, headline
  python bench/freeze.py new CASE CANDIDATE KIND    case skeleton + numbered sentences for the gold writer
  python bench/freeze.py search CASE TOOL QUERY     add search results to the case's evidence pack (commons_library, wikipedia)
  python bench/freeze.py fetch CASE URL...          add allowlisted pages to the evidence pack
  python bench/freeze.py show CASE                  numbered sentences and the evidence pack
  python bench/freeze.py check                      every case complete and consistent
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIV = HERE / "cases" / "private"
os.environ.setdefault("BBW_HOME", str(PRIV / "home"))
sys.path.insert(0, str(HERE.parent))
from bbw import ingest, research, sources  # noqa: E402
from bbw.decompose import decompose  # noqa: E402
from bbw.util import article_id, sha256  # noqa: E402

CAND = PRIV / "candidates.json"
GOLD_KEYS = ["key_claims", "verdicts", "problems", "credits", "fine", "must_keep", "expected_status"]


def collect(per_feed=4):
    ingest.user_requested()          # user's decision: BBW-research + Claude-User for fetches they ask for
    PRIV.mkdir(parents=True, exist_ok=True)
    cands = json.loads(CAND.read_text()) if CAND.exists() else {}
    for src in sources.audited(enabled_only=False):
        try:
            items = ingest.discover(src["url"], limit=60)
        except Exception as e:
            print(f"{src['id']}: feed not read: {e}")
            continue
        got = 0
        for it in items:
            if got >= per_feed or not sources.is_article(src, it["url"]):
                continue
            cid = article_id(it["url"])
            if cid in cands:
                continue
            try:
                meta, _ = ingest.fetch_article(it["url"], {**it, "source_id": src["id"], "areas": src.get("areas") or []})
            except ingest.NotPermitted as e:
                print(f"{src['id']}: NOT PERMITTED {it['url']}: {e}")
                continue
            except Exception as e:
                print(f"{src['id']}: failed {it['url']}: {type(e).__name__}: {e}")
                continue
            _, v, text = ingest.load(cid)
            (PRIV / "candidates").mkdir(exist_ok=True)
            (PRIV / "candidates" / f"{cid}.txt").write_text(text)
            cands[cid] = {"url": it["url"], "headline": meta.get("headline") or it["title"], "feed": src["id"],
                          "areas": src.get("areas") or [], "categories": src.get("categories") or [],
                          "published": it.get("published"), "words": len(text.split()), "sha256": v["sha256"]}
            got += 1
            CAND.write_text(json.dumps(cands, indent=1))
        print(f"{src['id']}: {got} new")
    print(f"{len(cands)} candidates in {CAND}")


def new(case, cid, kind):
    c = json.loads(CAND.read_text())[cid]
    text = (PRIV / "candidates" / f"{cid}.txt").read_text()
    (PRIV / f"{case}.txt").write_text(text)
    p = HERE / "cases" / f"{case}.json"
    if p.exists():
        sys.exit(f"{p} exists")
    p.write_text(json.dumps({"id": case, "kind": kind, "url": c["url"], "headline": c["headline"],
                             "text_file": f"{case}.txt", "evidence_file": f"{case}.evidence.json",
                             "text_sha256": sha256(text), "areas": c["areas"], "feed": c["feed"],
                             "key_claims": [], "verdicts": {}, "problems": [], "credits": [], "fine": [],
                             "must_keep": [], "expected_status": None, "gold_by": None}, indent=1))
    show(case)


def _pack(case):
    p = PRIV / f"{case}.evidence.json"
    return p, (json.loads(p.read_text()) if p.exists() else [])


def _add(case, docs):
    p, pack = _pack(case)
    have = {d["url"] for d in pack}
    for d in docs:
        meta, text = research.load_doc(d["id"])
        if meta["url"] not in have:
            pack.append({"url": meta["url"], "title": meta["title"], "text": text, "authority": meta.get("authority")})
            print("added", meta["url"], "|", meta["title"][:80])
    p.write_text(json.dumps(pack, indent=1))


def show(case):
    c = json.loads((HERE / "cases" / f"{case}.json").read_text())
    d = decompose(c["headline"], (PRIV / c["text_file"]).read_text())
    print(f"[h] {d['headline']['text']}")
    for s in d["sentences"]:
        print(f"[{s['id']}] {s['text']}")
    _, pack = _pack(case)
    for e in pack:
        print(f"EVIDENCE {e['url']} | {e['title'][:80]} | {len(e['text'].split())} words")


def rule_status(case):
    """The status BBW's desk would give with perfect agents and these gold verdicts (agents.desk):
    any CONFLICTING -> disagreement; SUPPORTED/REFUTED evidence for under half the key claims -> uncertain;
    otherwise published. The user decided (2026-12-19) that expected_status follows this rule."""
    v = [case.get("verdicts", {}).get(k["id"]) for k in case.get("key_claims", [])]
    if "CONFLICTING" in v:
        return "disagreement"
    if v and sum(x in ("SUPPORTED", "REFUTED") for x in v) / len(v) < 0.5:
        return "uncertain"
    return "published"


def check():
    ok = True
    for p in sorted((HERE / "cases").glob("*.json")):
        c = json.loads(p.read_text())
        if c["id"].startswith("example"):
            continue
        probs = []
        t = PRIV / c["text_file"]
        if not t.exists() or sha256(t.read_text()) != c["text_sha256"]:
            probs.append("text missing or changed")
        if not _pack(c["id"])[1]:
            probs.append("empty evidence pack")
        for k in GOLD_KEYS:
            if c.get(k) in (None, [], {}) and k not in ("fine", "credits", "problems", "verdicts"):
                probs.append(f"gold field {k} empty")
        if c.get("expected_status") != rule_status(c):
            probs.append(f"expected_status {c.get('expected_status')} but the desk rule gives {rule_status(c)}")
        if not c.get("gold_by"):
            probs.append("gold_by not set")
        if t.exists():
            ids = {"h"} | {s["id"] for s in decompose(c["headline"], t.read_text())["sentences"]}
            for k in c.get("key_claims", []):
                probs += [f"key claim {k['id']} cites unknown {s}" for s in k["sentences"] if s not in ids]
            for g in c.get("problems", []) + c.get("credits", []) + c.get("fine", []):
                if g["target"] not in ids:
                    probs.append(f"unknown target {g['target']}")
        print(c["id"], "OK" if not probs else probs)
        ok &= not probs
    return ok


if __name__ == "__main__":
    a = sys.argv[1:] or ["-h"]
    if a[0] == "collect":
        collect(int(a[1]) if len(a) > 1 else 4)
    elif a[0] == "list":
        for cid, c in sorted(json.loads(CAND.read_text()).items(), key=lambda x: x[1]["feed"]):
            print(cid, c["feed"], c["words"], c["headline"][:90])
    elif a[0] == "new":
        new(a[1], a[2], a[3])
    elif a[0] == "search":
        _add(a[1], research.TOOLS[a[2]](" ".join(a[3:])))
    elif a[0] == "fetch":
        for u in a[2:]:
            _add(a[1], research.fetch_url(u))
    elif a[0] == "show":
        show(a[1])
    elif a[0] == "check":
        sys.exit(0 if check() else 1)
    else:
        print(__doc__)
