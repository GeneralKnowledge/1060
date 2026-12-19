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
from stories import STORIES, with_judges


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
    ingest.add_manual(story["url"], story["headline"], story["text"])
    sid = article_id(story["url"])
    conn.execute("INSERT INTO stories(id,url,title,first_seen,state,bbc_version) VALUES(?,?,?,datetime('now'),'queued',1)",
                 (sid, story["url"], story["headline"]))
    conn.commit()
    print(newsroom.analyse(conn), flush=True)
    st = __import__("json").loads((work / "site" / "api" / "articles" / f"{sid}.json").read_text())
    print("  ", st["status"], "kept", len(st["bbw"]["sentences"]), "rejected", st["audit"]["rejected"], st["audit"]["rejected_reasons"])
    j = __import__("json").loads(sorted((work / "site" / "s" / sid).glob("r*.json"))[-1].read_text())
    print("   log:", [l["msg"] for l in j["log"] if l["agent"] in ("verifier", "desk")])
if (out / "api").exists():
    shutil.rmtree(out / "api")
shutil.copytree(work / "site" / "api", out / "api")
print("wrote", out / "api")
