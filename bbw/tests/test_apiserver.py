"""The community API: public reads come only from the exports; contributions follow the
editorial route; nothing is published without a person and a recorded reason."""
import json
import time

import pytest

from conftest import ROOT

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

EXPORTS = ROOT / "web" / "content" / "api"


@pytest.fixture
def api(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT))
    monkeypatch.setenv("BBW_DEV_AUTH", "1")
    monkeypatch.setenv("BBW_API_EXPORTS", str(EXPORTS))
    monkeypatch.setenv("BBW_COMMUNITY_DB", str(tmp_path / "c.db"))
    monkeypatch.setenv("BBW_UPLOAD_DIR", str(tmp_path / "up"))
    monkeypatch.setenv("BBW_COMMUNITY_INBOX", str(tmp_path / "inbox"))
    from apiserver.app import create_app
    app = create_app()
    c = TestClient(app)
    c.tmp = tmp_path
    c.store = app.state.store
    return c


def login(c, name, editor=False):
    r = c.post("/api/v1/auth/dev", json={"name": name}).json()
    if editor:
        c.store.set_role(r["user"]["id"], "editor")
    return {"Authorization": f"Bearer {r['token']}"}


def an_article():
    arts = json.loads((EXPORTS / "articles.json").read_text())
    a = json.loads((EXPORTS / "articles" / f"{arts[0]['id']}.json").read_text())
    return a, a["claims"][0]


def dispute_body(a, claim, **kw):
    return {"story_id": a["id"], "rev": a["rev"], "claim_id": claim["id"],
            "reason": "The published report says something different about this figure.",
            "urls": ["https://example.org/report"], **kw}


def test_public_reads_come_from_exports(api):
    r = api.get("/api/v1/stories").json()
    stories = json.loads((EXPORTS / "stories.json").read_text())
    assert r["total"] == len(stories)
    a, _ = an_article()
    assert api.get(f"/api/v1/stories/{a['id']}").json()["kind"] == "analysis"
    assert api.get("/api/v1/stories/../../etc").status_code == 404
    assert len(api.get("/api/v1/categories").json()["items"]) == 12
    assert api.get("/api/v1/investigations/housing-scotland-wales").status_code == 200
    scot = api.get("/api/v1/stories?area=scotland").json()["items"]
    assert scot and all(set(s["areas"]) & {x["id"] for x in api.get("/api/v1/regions").json()["items"]
                                           if x["id"] == "scotland" or x.get("parent") == "scotland"} for s in scot)
    assert api.get("/api/v1/search?q=bin").json()["items"]


def test_writes_need_sign_in_and_dev_auth_is_opt_in(api, monkeypatch):
    a, claim = an_article()
    assert api.post("/api/v1/disputes", json=dispute_body(a, claim)).status_code == 401
    assert api.get("/api/v1/me/saved").status_code == 401
    monkeypatch.setenv("BBW_DEV_AUTH", "")
    from apiserver.app import create_app
    assert TestClient(create_app()).post("/api/v1/auth/dev", json={"name": "x"}).status_code == 404
    monkeypatch.setenv("BBW_DEV_AUTH", "1")
    monkeypatch.setenv("BBW_ENV", "production")
    with pytest.raises(RuntimeError):
        create_app()


def test_saved_and_following(api):
    h = login(api, "ann")
    a, _ = an_article()
    assert api.put(f"/api/v1/me/saved/{a['id']}", headers=h).status_code == 200
    assert api.put("/api/v1/me/saved/nope", headers=h).status_code == 404
    assert api.get("/api/v1/me/saved", headers=h).json()["items"][0]["story_id"] == a["id"]
    assert api.put("/api/v1/me/following/area/england/london", headers=h).status_code == 200
    assert api.put("/api/v1/me/following/category/nonsense", headers=h).status_code == 404
    assert api.get("/api/v1/me/following", headers=h).json()["items"][0]["target"] == "england/london"


def test_dispute_is_pinned_to_claim_and_revision(api):
    h = login(api, "ann")
    a, claim = an_article()
    bad = dispute_body(a, claim, rev=a["rev"] + 5)
    assert api.post("/api/v1/disputes", json=bad, headers=h).status_code == 422
    bad = dispute_body(a, claim, claim_id="c999")
    assert api.post("/api/v1/disputes", json=bad, headers=h).status_code == 422
    d = api.post("/api/v1/disputes", json=dispute_body(a, claim), headers=h).json()
    assert d["status"] == "draft" and d["claim_text"] == claim["text"] and d["rev"] == a["rev"]
    other = dict(dispute_body(a, a["claims"][1]))
    assert api.patch(f"/api/v1/disputes/{d['id']}", json=other, headers=h).status_code == 409


def test_route_through_review_and_publication(api):
    h, ed = login(api, "ann"), login(api, "eve", editor=True)
    a, claim = an_article()
    d = api.post("/api/v1/disputes", json=dispute_body(a, claim, submit=True), headers=h).json()
    assert d["status"] == "editorial_review"
    assert [x["status"] for x in d["history"]] == ["submitted", "initial_checks", "editorial_review"]
    # Not public, and other readers can't see it.
    assert api.get(f"/api/v1/disputes/{d['id']}").status_code == 404
    assert api.get(f"/api/v1/disputes/{d['id']}", headers=login(api, "bob")).status_code == 404
    assert api.get(f"/api/v1/stories/{a['id']}/disputes").json()["items"] == []
    # A contributor cannot move their own submission; an editor needs a reason and a legal move.
    assert api.post(f"/api/v1/editor/submissions/{d['id']}/move", json={"to": "published", "reason": "x"}, headers=h).status_code == 403
    assert api.post(f"/api/v1/editor/submissions/{d['id']}/move", json={"to": "published", "reason": "skip"}, headers=ed).status_code == 409
    mv = lambda **b: api.post(f"/api/v1/editor/submissions/{d['id']}/move", json=b, headers=ed)  # noqa: E731
    assert mv(to="evidence_assessment", reason="worth checking").status_code == 200
    inbox = json.loads((api.tmp / "inbox" / f"{d['id']}.json").read_text())
    assert inbox["untrusted"] and "user_id" not in json.dumps(inbox) and "ann" not in json.dumps(inbox)
    assert mv(to="decided", reason="checked").status_code == 422          # needs an outcome
    assert mv(to="decided", reason="checked", outcome="supported", internal_note="desk only").status_code == 200
    assert mv(to="published", reason="reviewed").status_code == 422             # needs a public explanation
    assert mv(to="published", reason="reviewed", public_explanation="The report's table 3 gives a different figure.").status_code == 200
    pub = api.get(f"/api/v1/stories/{a['id']}/disputes").json()["items"]
    assert pub[0]["outcome"] == "supported" and pub[0]["contributor"] == "ann"
    assert "internal_note" not in json.dumps(pub)
    mine = api.get(f"/api/v1/disputes/{d['id']}", headers=h).json()
    assert "desk only" not in json.dumps(mine) and mine["history"][-1]["by"] == "BBW editors"
    assert any("Published" in n["text"] for n in api.get("/api/v1/me/notifications", headers=h).json()["items"])
    # Appeal reopens review.
    assert api.post(f"/api/v1/submissions/{d['id']}/appeal", json={"reason": "New evidence came out today."}, headers=h).json()["status"] == "appealed"


def test_flags_stop_at_initial_checks_and_duplicates_refused(api):
    h = login(api, "ann")
    a, claim = an_article()
    d = api.post("/api/v1/disputes", json=dispute_body(a, claim, submit=True, reason="Call me on 07700 900123 about this claim"),
                 headers=h).json()
    assert d["status"] == "initial_checks"
    again = api.post("/api/v1/disputes", json=dispute_body(a, claim), headers=h).json()
    assert api.post(f"/api/v1/submissions/{again['id']}/submit", headers=h).status_code == 409


def test_report_with_allegations_needs_a_person(api):
    h = login(api, "ann")
    body = {"title": "Missing flood defence money", "primary_category": "environment", "areas": ["wales"],
            "allegations": ["The council spent the grant on something else"], "questions": ["Where did the grant go?"],
            "timeline": [{"date": "2026-03-01", "event": "Grant announced"}], "credit": "confidential", "submit": True}
    assert api.post("/api/v1/reports", json=body | {"primary_category": "weather"}, headers=h).status_code == 422
    r = api.post("/api/v1/reports", json=body, headers=h).json()
    assert r["status"] == "initial_checks"
    ed = login(api, "eve", editor=True)
    flags = api.get(f"/api/v1/editor/submissions/{r['id']}", headers=ed).json()["moderation"]
    assert {"allegations", "confidential"} <= {m["check_name"] for m in flags if m["result"] == "needs_person"}
    assert api.get("/api/v1/editor/queue", headers=h).status_code == 403


def test_signed_upload(api):
    h = login(api, "ann")
    a, claim = an_article()
    d = api.post("/api/v1/disputes", json=dispute_body(a, claim), headers=h).json()
    pdf = b"%PDF-1.4 test document"
    r = api.post(f"/api/v1/disputes/{d['id']}/evidence", headers=h,
                 json={"kind": "file", "filename": "t.pdf", "content_type": "application/pdf", "size": len(pdf)}).json()
    url = r["upload_url"]
    assert api.put(url.replace(url[-4:], "0000"), content=pdf).status_code == 403   # tampered
    assert api.put(url, content=b"not a pdf at all!!!!!!").status_code in (413, 415)
    ok = api.put(url, content=pdf).json()["evidence"]
    assert ok["uploaded"] and ok["scan_status"] in ("unscanned", "clean")
    assert api.put(url, content=pdf).status_code == 403                            # single use
    assert api.post(f"/api/v1/disputes/{d['id']}/evidence", headers=h,
                    json={"kind": "file", "content_type": "application/x-sh", "size": 5}).status_code == 415
    ed = login(api, "eve", editor=True)
    if ok["scan_status"] == "unscanned":
        assert api.get(f"/api/v1/editor/evidence/{ok['id']}/file", headers=ed).status_code == 423
    stored = list((api.tmp / "up").iterdir())
    assert len(stored) == 1 and oct(stored[0].stat().st_mode)[-3:] == "600"


def test_sign_in_with_apple(api, monkeypatch):
    jwt = pytest.importorskip("jwt")
    from cryptography.hazmat.primitives.asymmetric import rsa
    from apiserver import auth
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(auth, "key_for_token", lambda t: key.public_key())
    monkeypatch.setenv("BBW_APPLE_CLIENT_ID", "org.example.bbw")
    now = int(time.time())
    good = jwt.encode({"iss": auth.APPLE_ISSUER, "aud": "org.example.bbw", "sub": "apple-123", "iat": now, "exp": now + 600}, key, "RS256")
    wrong_aud = jwt.encode({"iss": auth.APPLE_ISSUER, "aud": "other", "sub": "x", "iat": now, "exp": now + 600}, key, "RS256")
    assert api.post("/api/v1/auth/apple", json={"identity_token": wrong_aud}).status_code == 401
    r = api.post("/api/v1/auth/apple", json={"identity_token": good}).json()
    assert api.get("/api/v1/me", headers={"Authorization": f"Bearer {r['token']}"}).json()["role"] == "reader"
