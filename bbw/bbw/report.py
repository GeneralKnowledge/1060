"""Print a public-safe Markdown summary of the latest revision of each story
(excerpts clipped to 20 words, never the full original)."""
import json, sys
from collections import Counter
from pathlib import Path

from . import db
from .util import norm


def clip(t, n=20):
    w = norm(t or "").split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def main():
    conn = db.connect()
    rows = conn.execute("""SELECT p.story, p.rev, p.status, p.path, s.url, s.title FROM publications p JOIN stories s ON s.id=p.story
                           WHERE p.rev=(SELECT MAX(rev) FROM publications q WHERE q.story=p.story) ORDER BY p.t""").fetchall()
    for r in rows:
        st = json.loads(Path(r["path"]).with_suffix(".json").read_text())
        rc = st.get("rewrite_checked") or {}
        print(f"\n## {r['title']}\n{r['url']}\nstatus: {r['status']} (r{r['rev']}); models: "
              f"{sorted({c.get('backend') for c in st.get('calls', [])})}")
        print("BBW headline:", (rc.get("headline") or {}).get("text"))
        for s in rc.get("sentences", []):
            print(" -", s["text"], s.get("from"))
        for f in st.get("findings", []):
            print(f"* [{f['assessment']}/{f.get('polarity')}/{f.get('severity')}/{f.get('confidence')}/{f.get('label')}] "
                  f"\"{clip(f.get('excerpt'))}\" -> {f.get('finding')} | skeptic: {(f.get('skeptic') or {}).get('verdict')}"
                  f" | evidence: {[e['doc'] for e in f.get('evidence', [])]}")
        for f in st.get("overruled", []):
            print(f"x OVERRULED [{f['assessment']}] {f.get('finding')} | {(f.get('skeptic') or {}).get('argument')}")
        # reasons only (gate names, claim problems), never article text
        gates_hit = Counter(f"claim not grounded: {(c.get('ground_problem') or '?').split(' (')[0]}"
                            for c in st.get("claims") or [] if not c.get("grounded"))
        gates_hit.update(clip(x.get("gate") or "?", 8) for x in st.get("rejected") or []
                         if not (x.get("item") or {}).get("ground_problem"))
        gates_hit.update(g.split(":")[0] for r in st.get("rewrite_rejected") or [] for g in r.get("reasons", []))
        for r in (st.get("rewrite_rejected") or [])[:8]:   # ids and gate names only
            print(f"  rewrite sentence from {(r.get('sentence') or {}).get('from')}: {'; '.join(x.split(':')[0] for x in r.get('reasons', []))}")
        for c in st.get("claims") or []:
            if not c.get("grounded"):
                print(f"  claim {c.get('id')} cites {c.get('sentences')}: {clip(c.get('ground_problem'), 25)}")
        for g, n in gates_hit.most_common():
            print(f"  rejected x{n}: {clip(g, 30)}")
        if st.get("withheld_reasons"):
            print("  withheld because:" if st.get("status") == "withheld" else "  desk notes:", "; ".join(st["withheld_reasons"]))
        for l in st.get("log", []):
            print(f"  log {l['t']} {l['agent']}: {l['msg']}")
    for r in conn.execute("SELECT id, state, note FROM stories WHERE state IN ('needs_text','failed','retry','paused')"):
        print("not analysed:", r["id"], r["state"], (r["note"] or "")[:200])


if __name__ == "__main__":
    main()
