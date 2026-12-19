import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("BBW_HOME", str(tmp_path))
    monkeypatch.setenv("BBW_FETCH_MODE", "")          # each test starts autonomous; user_requested() may set it
    monkeypatch.setenv("BBW_SITE", str(tmp_path / "site"))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "METHOD.md").write_text("method")
    for m in [m for m in list(sys.modules) if m == "bbw" or m.startswith("bbw.")]:
        del sys.modules[m]
    import bbw.util  # noqa: F401  (re-reads BBW_HOME)
    return tmp_path


class Script:
    def __init__(self, answers):
        from stories import with_judges
        self.a = with_judges(answers)
        self.seen = {}

    def ask(self, role, system, user, schema_hint=None):
        assert "Never invent a source" in system
        self.seen[role] = user
        x = self.a[role]
        return (x(user) if callable(x) else x), {"backend": "script"}


def run_story(story, answers_fn, monkeypatch, tweak=None):
    """Run one fictional story through the real newsroom. tweak(answers, E) may edit answers."""
    import json
    from bbw import agents, db, ingest, newsroom, research
    from bbw.util import RUNS, article_id
    E = {k: research.store_doc(f"https://example.invalid/demo/doc/{k}", t, txt, "primary")["id"]
         for k, (t, txt) in story["docs"].items()}
    monkeypatch.setitem(research.TOOLS, "commons_library", lambda q: [research.load_doc(e)[0] for e in E.values()])
    answers = answers_fn(E)
    if tweak:
        tweak(answers, E)
    script = Script(answers)
    monkeypatch.setattr(agents, "get_backend", lambda: script)
    ingest.add_manual(story["url"], story["headline"], story["text"], areas=story.get("areas", []))
    sid = article_id(story["url"])
    conn = db.connect()
    conn.execute("INSERT OR IGNORE INTO stories(id,url,title,first_seen,state,bbc_version) VALUES(?,?,?,'t','queued',1)",
                 (sid, story["url"], story["headline"]))
    conn.execute("UPDATE stories SET state='queued' WHERE id=?", (sid,))
    conn.commit()
    out = newsroom.analyse(conn)
    rev = sorted((RUNS.parent / "site" / "s" / sid).glob("r*.json"))
    st = json.loads(rev[-1].read_text()) if rev else None
    return out, st, conn, sid, E, script
