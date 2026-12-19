"""Run ONE frozen case on ONE backend in an empty BBW_HOME. Called by run_bench.py.
Usage: run_case.py CASE_JSON OUT_JSON   (backend from BBW_BACKEND; BBW_HOME set by the caller)"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "demo"))
from bbw import agents, db, ingest, newsroom, research  # noqa: E402
from bbw.util import RUNS, article_id  # noqa: E402

case = json.loads(Path(sys.argv[1]).read_text())
out_path = Path(sys.argv[2])


def load_private(ref, suffix):
    if ref.startswith("demo:"):          # fictional demo case: text and evidence from demo/stories.py
        import stories
        s = getattr(stories, ref.split(":")[1])
        return s["text"] if suffix == "txt" else [{"url": f"https://example.invalid/demo/doc/{k}", "title": t, "text": x}
                                                  for k, (t, x) in s["docs"].items()]
    p = HERE / "cases" / "private" / ref
    return p.read_text() if suffix == "txt" else json.loads(p.read_text())


text = load_private(case["text_file"], "txt")
pack = [research.store_doc(d["url"], d["title"], d["text"], "primary") for d in load_private(case["evidence_file"], "evidence")]
frozen = lambda *a, **k: [research.load_doc(d["id"])[0] for d in pack]   # every tool returns the same frozen pack
for name in list(research.TOOLS):
    research.TOOLS[name] = frozen

script = None
if case.get("script"):                   # tests only: scripted answers instead of a model
    import stories
    from stories import with_judges
    E = {k: d["id"] for k, d in zip(getattr(stories, case["text_file"].split(":")[1])["docs"], pack)}
    answers = with_judges(getattr(stories, case["script"])(E))

    class Script:
        name = "script"
        def ask(self, role, system, user, schema_hint=None):
            x = answers[role]
            return (x(user) if callable(x) else x), {"backend": "script", "cost_usd": 0.0}
    agents.get_backend = lambda: Script()

ingest.add_manual(case["url"], case["headline"], text, areas=case.get("areas", []))
sid = article_id(case["url"])
conn = db.connect()
conn.execute("INSERT INTO stories(id,url,title,first_seen,state,bbc_version) VALUES(?,?,?,datetime('now'),'queued',1)",
             (sid, case["url"], case["headline"]))
conn.commit()
t0 = time.time()
summary = newsroom.analyse(conn)
row = conn.execute("SELECT state, note FROM stories WHERE id=?", (sid,)).fetchone()
revs = sorted((RUNS.parent / "site" / "s" / sid).glob("r*.json"))
state = json.loads(revs[-1].read_text()) if revs else None
art_p = RUNS.parent / "site" / "api" / "articles" / f"{sid}.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"case": case["id"], "seconds": round(time.time() - t0, 1), "summary": summary,
                                "final_state": row["state"], "note": row["note"], "state": state,
                                "article": json.loads(art_p.read_text()) if art_p.exists() else None}, indent=1))
print(case["id"], row["state"], row["note"] or "")
