"""Scout, monitor and the newsroom loop.

scout:    poll the RSS feed, add new stories, archive them (if fetching is permitted)
monitor:  re-fetch analysed stories at +1h, +6h, +24h, +72h, +7d; a changed BBC text
          queues a re-analysis and a new BBW revision (logged on Our own goals)
analyse:  run the agent graph on queued stories; pauses on missing model answers,
          retries technical failures with backoff and keeps the failure record
"""
import datetime as dt, time, traceback

from . import db, export, ingest, publisher, sources
from .graph import build, run_story
from .llm import Pending
from .util import article_id, now

RECHECK_HOURS = [1, 6, 24, 72, 168]
MAX_ATTEMPTS = 4


def _at(hours):
    return (dt.datetime.utcnow() + dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def scout(conn, limit=10, fetch=True, only=None):
    """Poll every enabled audited source in the registry (or the ones named in `only`)."""
    added = 0
    for src in sources.audited(enabled_only=not only):
        if only and src["id"] not in only:
            continue
        try:
            items = ingest.discover(src["url"], limit=50)
        except Exception as ex:
            db.event(conn, "-", "scout_failure", f"{src['id']}: {type(ex).__name__}: {ex}")
            continue
        for it in items:
            if not sources.is_article(src, it["url"]):
                continue
            sid = article_id(it["url"])
            if conn.execute("SELECT 1 FROM stories WHERE id=?", (sid,)).fetchone():
                continue
            if added >= limit:
                break
            prov = db.provisional(src, it["title"])
            conn.execute("INSERT INTO stories(id,url,title,first_seen,state,next_check,source,primary_category,categories,areas,classified_by)"
                         " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                         (sid, it["url"], it["title"], now(), "discovered", _at(RECHECK_HOURS[0]), src["id"],
                          prov["primary_category"], prov["categories"], prov["areas"], prov["classified_by"]))
            db.event(conn, sid, "discovered", f"{src['id']}: {it['title']}")
            added += 1
            if fetch:
                archive(conn, sid, {**it, "source_id": src["id"], "areas": src.get("areas") or []})
    conn.commit()
    export.write_queue(conn)
    return added


def archive(conn, sid, rss_item=None):
    url = conn.execute("SELECT url FROM stories WHERE id=?", (sid,)).fetchone()["url"]
    try:
        meta, new = ingest.fetch_article(url, rss_item)
    except ingest.NotPermitted as e:
        conn.execute("UPDATE stories SET state='needs_text', note=? WHERE id=?", (str(e), sid))
        db.event(conn, sid, "not_permitted", str(e))
        return False
    v = meta["versions"][-1]["n"]
    conn.execute("UPDATE stories SET bbc_version=?, state=CASE WHEN analysed_version<? THEN 'queued' ELSE state END WHERE id=?",
                 (v, v, sid))
    if new and v > 1:
        db.event(conn, sid, "bbc_changed", f"v{v - 1} -> v{v}")
    conn.commit()
    return True


def monitor(conn):
    due = conn.execute("SELECT id, checks_done FROM stories WHERE next_check<=? AND checks_done<?",
                       (now(), len(RECHECK_HOURS))).fetchall()
    for r in due:
        archive(conn, r["id"])
        k = r["checks_done"] + 1
        nxt = _at(RECHECK_HOURS[k] - RECHECK_HOURS[k - 1]) if k < len(RECHECK_HOURS) else None
        conn.execute("UPDATE stories SET checks_done=?, next_check=? WHERE id=?", (k, nxt, r["id"]))
    conn.commit()
    return len(due)


def analyse(conn, graph=None, limit=5, ids=None):
    """ids: analyse exactly these stories (any state, e.g. withheld after a gates fix) instead of
    the next `limit` from the queue."""
    graph = graph or build()
    if ids:
        rows = conn.execute(f"SELECT * FROM stories WHERE id IN ({','.join('?' * len(ids))}) ORDER BY first_seen",
                            list(ids)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM stories WHERE state IN ('queued','retry','paused') ORDER BY first_seen LIMIT ?",
                            (limit,)).fetchall()
    summary = []
    for r in rows:
        sid, v = r["id"], r["bbc_version"]
        try:
            rerun = None
            if ids:   # a named story: a fresh run, numbered after the revisions already published
                rerun = (conn.execute("SELECT MAX(rev) FROM publications WHERE story=?", (sid,)).fetchone()[0] or 0) + 1
                rerun = rerun if rerun > 1 else None
            st = run_story(graph, sid, v, rerun=rerun)
        except Pending as p:
            conn.execute("UPDATE stories SET state='paused', note=? WHERE id=?", (f"awaiting model answer {p}", sid))
            summary.append((sid, "paused"))
            continue
        except Exception as ex:
            att = r["attempts"] + 1
            state = "retry" if att < MAX_ATTEMPTS and not getattr(ex, "permanent", False) else "failed"
            conn.execute("UPDATE stories SET state=?, attempts=?, note=? WHERE id=?",
                         (state, att, f"{type(ex).__name__}: {ex}", sid))
            db.event(conn, sid, "failure", traceback.format_exc()[-2000:])
            summary.append((sid, state))
            continue
        prev = conn.execute("SELECT MAX(rev) FROM publications WHERE story=?", (sid,)).fetchone()[0]
        reason = ("first analysis" if not prev else
                  f"BBC article changed (now version {v})" if (r["analysed_version"] or 0) < v else
                  "re-analysed after a change to BBW's own checks")
        if st.get("classification"):
            db.classify(conn, sid, st["classification"])
        rev = publisher.publish(conn, st, reason)
        conn.execute("UPDATE stories SET state=?, analysed_version=?, attempts=0, note=NULL WHERE id=?",
                     (st["status"], v, sid))
        summary.append((sid, f"{st['status']} r{rev}"))
    conn.commit()
    export.write_queue(conn)
    return summary


def loop(interval=300, fetch=True):
    """Unattended: always the autonomous robots rule, whatever the environment says."""
    import os
    from . import policy
    os.environ.pop("BBW_FETCH_MODE", None)
    policy._mode = "autonomous"
    conn = db.connect()
    graph = build()
    while True:
        try:
            scout(conn, fetch=fetch)
            monitor(conn)
        except Exception as ex:
            db.event(conn, "-", "scout_failure", f"{type(ex).__name__}: {ex}")
        analyse(conn, graph)
        time.sleep(interval)
