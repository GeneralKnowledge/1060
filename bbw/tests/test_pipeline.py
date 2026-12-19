"""End-to-end test on a FICTIONAL article with scripted agent answers and a
fake evidence tool, so no network or model is needed."""
import importlib, json, os, sys
from pathlib import Path

import pytest

ARTICLE = """Residents in Fictiontown have been left furious after the council axed weekly bin collections, sparking a row with opposition councillors.
The council said collections would move to every two weeks from 1 March to save £1.2m a year.
Opposition leader Jane Doe claimed the change would cause "rubbish piling up in the streets".
Fly-tipping in the town has soared in recent years.
Council leader John Roe said: "This is a difficult decision but the budget gap is real."
The change could lead to more rats, campaigners warned."""

EVIDENCE = """Fictiontown Council budget report 2026.
The council faces a budget gap of £4.8m in 2026-27.
Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25.
Fortnightly collections are expected to save £1.2m a year."""


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("BBW_HOME", str(tmp_path))
    monkeypatch.setenv("BBW_SITE", str(tmp_path / "site"))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "METHOD.md").write_text("method")
    for m in [m for m in list(sys.modules) if m == "bbw" or m.startswith("bbw.")]:
        del sys.modules[m]
    import bbw.util, bbw.research, bbw.agents, bbw.ingest
    return tmp_path


def script(research):
    def fake_tool(q):
        return [research.store_doc("https://example.invalid/fictiontown-budget", "Fictiontown budget report (fictional)",
                                   EVIDENCE, "primary")]
    research.TOOLS["commons_library"] = fake_tool
    eid = fake_tool("x")[0]["id"]
    return eid, {
        "reader": {"claims": [
            {"id": "c1", "sentences": ["s2"], "text": "Collections move to fortnightly from 1 March to save £1.2m a year",
             "type": "attributed", "attributed_to": "the council", "check_worthy": 2, "question": "council budget papers"},
            {"id": "c2", "sentences": ["s4"], "text": "Fly-tipping has soared in recent years", "type": "fact",
             "attributed_to": None, "check_worthy": 2, "question": "fly-tipping statistics"},
            {"id": "c3", "sentences": ["s3"], "text": "The change will cause rubbish to pile up", "type": "prediction",
             "attributed_to": "Jane Doe", "check_worthy": 0, "question": None}]},
        "researcher_plan": {"queries": [{"claim": "c2", "tool": "commons_library", "query": "Fictiontown fly-tipping"}]},
        "researcher_read": {"evidence": [
            {"claim": "c2", "doc": eid, "snippet": "Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25.", "label": "REFUTES", "note": ""},
            {"claim": "c1", "doc": eid, "snippet": "Fortnightly collections are expected to save £1.2m a year.", "label": "SUPPORTS", "note": ""},
            {"claim": "c1", "doc": eid, "snippet": "This snippet was invented by the model.", "label": "SUPPORTS", "note": ""}]},
        "auditor": {"findings": [
            {"id": "f1", "assessment": "evidence", "polarity": "problem", "target": "s4",
             "excerpt": "Fly-tipping in the town has soared in recent years.", "finding": "Official figures show a small fall.",
             "suggested": "Recorded fly-tipping fell slightly between 2023-24 and 2024-25.", "claims": ["c2"],
             "evidence": [{"doc": eid, "snippet": "Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25."}],
             "label": "REFUTED", "severity": "significant", "confidence": "high", "uncertain": "Unrecorded incidents."},
            {"id": "f2", "assessment": "language", "polarity": "problem", "target": "s1", "excerpt": "left furious",
             "finding": "No resident is quoted.", "suggested": "Some residents objected", "claims": [], "evidence": [],
             "label": None, "severity": "minor", "confidence": "medium", "uncertain": ""},
            {"id": "f3", "assessment": "evidence", "polarity": "credit", "target": "s2", "excerpt": "to save £1.2m a year",
             "finding": "The saving matches the budget report.", "claims": ["c1"],
             "evidence": [{"doc": eid, "snippet": "Fortnightly collections are expected to save £1.2m a year."}],
             "label": "SUPPORTED", "severity": "note", "confidence": "high", "uncertain": ""},
            {"id": "f4", "assessment": "framing", "polarity": "problem", "target": "s3", "excerpt": "a phrase not in the article",
             "finding": "invented excerpt", "claims": [], "evidence": [], "severity": "minor", "confidence": "low"},
            {"id": "f5", "assessment": "language", "polarity": "problem", "target": "s3", "excerpt": "claimed",
             "finding": "'claimed' implies doubt.", "suggested": "said", "claims": ["c3"], "evidence": [],
             "label": None, "severity": "minor", "confidence": "medium", "uncertain": ""}]},
        "skeptic": {"reviews": [
            {"finding": "f1", "verdict": "upheld", "argument": "Recent years could mean a longer period.", "counter_evidence": []},
            {"finding": "f2", "verdict": "weakened", "argument": "Opposition councillors are quoted.", "counter_evidence": []},
            {"finding": "f5", "verdict": "overturned", "argument": "'Claimed' is used for a prediction, which is fair.", "counter_evidence": []}],
            "missed_credit": [{"target": "s5", "excerpt": "Council leader John Roe said", "finding": "The council's case is quoted directly."}],
            "searches": []},
        "writer": {"headline": {"text": "Fictiontown council moves bin collections to fortnightly", "from": ["c1", eid]},
                   "sentences": [
                       {"text": "Fictiontown Council will collect bins every two weeks from 1 March, saying the change saves £1.2m a year.", "from": ["c1", eid]},
                       {"text": "Recorded fly-tipping fell from 1,210 to 1,150 incidents between 2023-24 and 2024-25.", "from": ["c2", eid]},
                       {"text": "Jane Doe, the opposition leader, said rubbish would pile up.", "from": ["c3"]},
                       {"text": "The council faces a budget gap of £4.8m in 2026-27, according to its budget report.", "from": [eid]},
                       {"text": "Council leader John Roe said the budget gap was real.", "from": ["c1"]},
                       {"text": "Campaigners warned that the change could lead to more rats.", "from": ["c3"]},
                       {"text": "Opposition councillors have criticised the decision.", "from": ["c3"]},
                       {"text": "Rubbish will pile up in the streets.", "from": ["c3"]},
                       {"text": "The change will cost 300 jobs, Mayor Smith said.", "from": ["c1"]},
                       {"text": "Residents in Fictiontown have been left furious after the council axed weekly bin collections.", "from": ["c1"]}],
                   "changes": [{"finding": "f1", "original": "has soared in recent years", "bbw": "fell slightly", "why": "official figures"}],
                   "uncertain": ["Whether unrecorded fly-tipping changed."]},
        "verifier": {"checks": [{"n": 1, "ok": True}, {"n": 2, "ok": True}, {"n": 3, "ok": True}, {"n": 4, "ok": True}, {"n": 5, "ok": True}, {"n": 6, "ok": True}, {"n": 7, "ok": False, "problem": "sources do not mention criticism by councillors in general"}]},
    }


class Script:
    def __init__(self, answers):
        self.a = answers

    def ask(self, role, system, user, schema_hint=None):
        assert "Never invent a source" in system
        return self.a[role], {"backend": "script"}


def test_newsroom_end_to_end(env, monkeypatch):
    import bbw.agents as agents, bbw.research as research, bbw.db as db, bbw.newsroom as newsroom, bbw.ingest as ingest
    eid, answers = script(research)
    monkeypatch.setattr(agents, "get_backend", lambda: Script(answers))
    meta, _ = ingest.add_manual("https://example.invalid/fictiontown-bins", "Fury as council axes weekly bin collections", ARTICLE)
    conn = db.connect()
    sid = meta["versions"] and __import__("bbw.util").util.article_id("https://example.invalid/fictiontown-bins")
    conn.execute("INSERT INTO stories(id,url,title,first_seen,state,bbc_version) VALUES(?,?,?,?,?,?)",
                 (sid, "https://example.invalid/fictiontown-bins", "Fury as council axes weekly bin collections", "t", "queued", 1))
    conn.commit()
    out = newsroom.analyse(conn)
    assert out == [(sid, "uncertain r1")], out   # f2 is a low-confidence problem
    st = json.loads((env / "site" / "s" / sid / "r1.json").read_text())
    ids = {f["id"] for f in st["findings"]}
    assert ids == {"f1", "f2", "f3", "k1"}                 # f4 (invented excerpt) G1, f5 overturned
    assert [f["id"] for f in st["overruled"]] == ["f5"]
    f2 = next(f for f in st["findings"] if f["id"] == "f2")
    assert f2["confidence"] == "low"                         # weakened by Skeptic
    texts = [s["text"] for s in st["rewrite_checked"]["sentences"]]
    assert len(texts) == 6, texts
    assert not any("300" in t for t in texts)                 # G3/G5
    assert not any(t.startswith("Rubbish will pile") for t in texts)  # G4
    assert not any("left furious" in t for t in texts)        # G9 copy
    html = (env / "site" / "s" / sid / "index.html").read_text()
    assert "Not affiliated with" in html and "Fair cop" in html and "The Skeptic objected" in html
    assert ARTICLE.splitlines()[0] not in html               # never the full original
    assert "/100" not in html

    # BBC corrects the story -> new BBW revision, logged on Our own goals
    ingest.add_manual("https://example.invalid/fictiontown-bins", "Council moves to fortnightly bin collections",
                      ARTICLE.replace("Fly-tipping in the town has soared in recent years.\n", ""))
    conn.execute("UPDATE stories SET bbc_version=2, state='queued' WHERE id=?", (sid,))
    conn.commit()
    out = newsroom.analyse(conn)
    assert out[0][1].endswith("r2")
    goals = json.loads((env / "site" / "own-goals.json").read_text())
    assert goals[-1]["rev"] == 2 and "BBC article changed" in goals[-1]["reason"]
    assert (env / "site" / "s" / sid / "r1.html").exists()     # history kept


def test_decompose_counts():
    from bbw.decompose import decompose
    d = decompose("Fury as council axes collections", ARTICLE)
    assert d["counts"]["sentences"] == 6
    assert "soared" in d["sentences"][3]["loaded"]
    assert "claimed" in d["sentences"][2]["loaded_say"]
