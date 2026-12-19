"""bbw command line.

  python -m bbw scout [--no-fetch] [--requested]   discover new BBC stories (and archive if permitted);
                                       --requested: a run the user asked for (robots.txt: BBW-research + Claude-User)
  python -m bbw add URL HEADLINE FILE  archive article text you supplied (when fetching is not permitted)
  python -m bbw analyse                run the newsroom on queued stories (resumes paused ones)
  python -m bbw monitor                re-check analysed stories for BBC changes
  python -m bbw loop [SECONDS]         scout + monitor + analyse forever
  python -m bbw status                 stories, states and pending model prompts
  python -m bbw analyse --stories ID,ID   analyse exactly these stories (any state)
  python -m bbw site                   re-render index pages
  python -m bbw sources --probe        check every evidence source: robots.txt, and that its search page returns results
  python -m bbw usage                  model calls, tokens and estimated cost per backend, agent and story
"""
import sys

from . import db, ingest, newsroom, publisher
from .util import RUNS, article_id, now


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, conn = argv[0], db.connect()
    if cmd == "scout":
        if "--requested" in argv:
            ingest.user_requested()
        print("added", newsroom.scout(conn, fetch="--no-fetch" not in argv))
    elif cmd == "add":
        url, headline, path = argv[1], argv[2], argv[3]
        standfirst = argv[4] if len(argv) > 4 else ""
        meta, new = ingest.add_manual(url, headline, open(path).read(), standfirst)
        sid = article_id(url)
        v = meta["versions"][-1]["n"]
        conn.execute("INSERT OR IGNORE INTO stories(id,url,title,first_seen,state) VALUES(?,?,?,?,?)",
                     (sid, url, headline, now(), "queued"))
        conn.execute("UPDATE stories SET bbc_version=?, state=CASE WHEN analysed_version<? THEN 'queued' ELSE state END WHERE id=?",
                     (v, v, sid))
        conn.commit()
        print(sid, f"v{v}", "new" if new else "unchanged")
    elif cmd == "analyse":
        if len(argv) > 2 and argv[1] == "--stories":     # exactly these ids, any state
            out = newsroom.analyse(conn, ids=[x for x in argv[2].split(",") if x])
        else:
            out = newsroom.analyse(conn, limit=int(argv[1]) if len(argv) > 1 else 5)
        for s in out:
            print(*s)
    elif cmd == "monitor":
        print("checked", newsroom.monitor(conn))
    elif cmd == "loop":
        newsroom.loop(int(argv[1]) if len(argv) > 1 else 300)
    elif cmd == "status":
        for r in conn.execute("SELECT id,state,bbc_version,analysed_version,title,note FROM stories ORDER BY first_seen"):
            print(r["id"], r["state"], f"bbc v{r['bbc_version']}", f"analysed v{r['analysed_version']}", r["title"][:60], r["note"] or "")
        pend = sorted((RUNS / "mailbox" / "pending").glob("*.json")) if (RUNS / "mailbox" / "pending").exists() else []
        done = {p.name for p in (RUNS / "mailbox" / "answers").glob("*.json")} if (RUNS / "mailbox" / "answers").exists() else set()
        print("pending prompts:", [p.stem for p in pend if p.name not in done])
    elif cmd == "sources":
        from . import research, sources
        ingest.user_requested()          # the user asked for this check
        for src in sources.sources():
            if src["role"] != "evidence":
                continue
            line = [src["id"]]
            for h in src.get("hosts", []):
                try:
                    ok = research.robots_ok(f"https://{h}/")
                    state = "ok" if ok else ("robots.txt UNREACHABLE" if research._robots.get(f"https://{h}") is None else "DISALLOWED")
                    line.append(f"{h} robots {state}")
                except Exception as e:
                    line.append(f"{h} unreachable ({type(e).__name__})")
            if "--probe" in argv:
                if src.get("search"):
                    try:
                        docs = research.site_search(src, "waiting times" if "health" in src["categories"] else "budget", n=1)
                        line.append(f"search {'OK: ' + docs[0]['url'] if docs else 'NO RESULTS'}")
                    except Exception as e:
                        line.append(f"search failed ({type(e).__name__}: {e})")
                else:
                    line.append("no search adapter (fetch_url only)")
                if src.get("probe_url"):
                    try:
                        docs = research.fetch_url(src["probe_url"])
                        line.append(f"known page {'OK, ' + str(docs[0]['chars']) + ' chars' if docs else 'NO TEXT'}")
                    except Exception as e:
                        line.append(f"known page failed ({type(e).__name__}: {e})")
            print(" | ".join(line))
    elif cmd == "usage":
        import json
        from collections import defaultdict
        p = RUNS / "usage.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
        for key in ("backend", "role", "story"):
            agg = defaultdict(lambda: [0, 0, 0, 0.0])
            for r in rows:
                a = agg[r.get(key)]
                a[0] += 1; a[1] += r.get("input_tokens") or 0; a[2] += r.get("output_tokens") or 0; a[3] += r.get("cost_usd") or 0
            print(f"by {key}:")
            for k, (n, i, o, c) in sorted(agg.items(), key=lambda x: -x[1][3]):
                print(f"  {k}: {n} calls, {i} in, {o} out, ${c:.4f}")
    elif cmd == "site":
        publisher.render_index(conn)
    else:
        print(__doc__)


main(sys.argv[1:])
