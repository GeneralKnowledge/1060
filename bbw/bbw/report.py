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
        gates_hit = Counter((x.get("gate") or "?") + (f" [{(x.get('item') or {}).get('ground_problem')}]"
                            if (x.get("item") or {}).get("ground_problem") else "") for x in st.get("rejected", []))
        for g, n in gates_hit.most_common():
            print(f"  rejected x{n}: {clip(g, 30)}")
        for l in st.get("log", []):
            print(f"  log {l['t']} {l['agent']}: {l['msg']}")
    for r in conn.execute("SELECT id, state, note FROM stories WHERE state IN ('needs_text','failed','retry','paused')"):
        print("not analysed:", r["id"], r["state"], (r["note"] or "")[:200])


if __name__ == "__main__":
    main()
