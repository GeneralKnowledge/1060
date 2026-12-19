"""Run the three fictional demo stories through the real newsroom (scripted
answers instead of a model) and write the website's demo data.
Usage: python demo/build_demo.py OUT_SITE_DIR"""
import os, shutil, sys, tempfile
from pathlib import Path

out = Path(sys.argv[1]).resolve()
work = Path(tempfile.mkdtemp(prefix="bbw-demo-"))
os.environ.update(BBW_HOME=str(work), BBW_SITE=str(work / "site"), BBW_DEMO="1")
(work / "docs").mkdir()
shutil.copy(Path(__file__).resolve().parent.parent / "docs" / "METHOD.md", work / "docs" / "METHOD.md")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbw import agents, db, ingest, newsroom, research
from bbw.util import article_id
from stories import INVESTIGATIONS, QUEUE, STORIES, with_judges


class Script:
    def __init__(self, a): self.a = with_judges(a)
    def ask(self, role, system, user, schema_hint=None):
        x = self.a[role]
        return (x(user) if callable(x) else x), {"backend": "demo-script (fictional)"}


conn = db.connect()
for story, answers in STORIES:
    E = {k: research.store_doc(f"https://example.invalid/demo/doc/{k}", t, txt, "primary")["id"] for k, (t, txt) in story["docs"].items()}
    research.TOOLS["commons_library"] = lambda q, E=E: [research.load_doc(e)[0] for e in E.values()]
    agents.get_backend = lambda a=answers(E): Script(a)
    ingest.add_manual(story["url"], story["headline"], story["text"], source_id="demo", areas=story["areas"])
    sid = article_id(story["url"])
    prov = db.provisional({"categories": [story["category"]], "areas": story["areas"]}, story["headline"])
    conn.execute("INSERT INTO stories(id,url,title,first_seen,state,bbc_version,source,primary_category,categories,areas,classified_by)"
                 " VALUES(?,?,?,datetime('now'),'queued',1,'demo',?,?,?,?)",
                 (sid, story["url"], story["headline"], prov["primary_category"], prov["categories"], prov["areas"], "feed"))
    conn.commit()
    print(newsroom.analyse(conn), flush=True)
    st = __import__("json").loads((work / "site" / "api" / "articles" / f"{sid}.json").read_text())
    print("  ", st["status"], "kept", len(st["bbw"]["sentences"]), "rejected", st["audit"]["rejected"], st["audit"]["rejected_reasons"])
    j = __import__("json").loads(sorted((work / "site" / "s" / sid).glob("r*.json"))[-1].read_text())
    print("   log:", [l["msg"] for l in j["log"] if l["agent"] in ("verifier", "desk")])
for i, (headline, cat, areas, state) in enumerate(QUEUE):
    url = f"https://example.invalid/demo/queue/{i}"
    prov = db.provisional({"categories": [cat], "areas": areas}, headline)
    conn.execute("INSERT INTO stories(id,url,title,first_seen,state,primary_category,categories,areas,classified_by,source)"
                 " VALUES(?,?,?,datetime('now', ?),?,?,?,?,?,'demo')",
                 (article_id(url), url, headline, f"-{i * 3} hours", state, prov["primary_category"], prov["categories"],
                  prov["areas"], "demo label"))
conn.commit()
from bbw import export
export.write_queue(conn)
print("investigations:", [i["id"] for i in export.write_investigations(INVESTIGATIONS)])
if (out / "api").exists():
    shutil.rmtree(out / "api")
shutil.copytree(work / "site" / "api", out / "api")
print("wrote", out / "api")
