"""BBW API v1: one interface for the website, the iPhone app and community contributions.

Reading endpoints serve the newsroom's published JSON (never its database). Writing endpoints
take community contributions into a separate store, where they are unverified material on a
traceable route through editorial review. Nothing here can publish a finding, change a story,
or let software publish a community allegation: publishing a dispute outcome is an editor's
decision with a recorded reason.

Run: `python -m apiserver serve` (see apiserver/README.md).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from . import auth
from .publication import Publication
from .store import EDITOR_MOVES, OUTCOMES, STATUS_TEXT, Store

ROOT = Path(__file__).resolve().parent.parent

Credit = Literal["named", "pseudonymous", "confidential"]
Confidentiality = Literal["public", "confidential", "restricted"]
FOLLOW_KINDS = ("category", "area", "investigation", "story")

ALLOWED_TYPES = {
    "application/pdf": (b"%PDF-",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "text/plain": None,
    "text/csv": None,
}
PERSONAL_DATA = [re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), re.compile(r"(?:\+44\s?|\b0)\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}\b")]


class Settings:
    def __init__(self):
        e = os.environ.get
        self.exports = Path(e("BBW_API_EXPORTS", str(ROOT / "web" / "content" / "api")))
        self.db = Path(e("BBW_COMMUNITY_DB", str(ROOT / "runs" / "community" / "community.db")))
        self.uploads = Path(e("BBW_UPLOAD_DIR", str(ROOT / "runs" / "community" / "uploads")))
        self.inbox = Path(e("BBW_COMMUNITY_INBOX", str(ROOT / "runs" / "community" / "inbox")))
        self.max_upload = int(float(e("BBW_MAX_UPLOAD_MB", "10")) * 1024 * 1024)
        self.max_per_day = int(e("BBW_MAX_SUBMISSIONS_PER_DAY", "10"))
        self.upload_secret = (e("BBW_UPLOAD_SECRET") or secrets.token_hex(32)).encode()
        self.public_base = e("BBW_PUBLIC_BASE", "")


# --- request bodies --------------------------------------------------------------------------
def _urls(v: list[str]) -> list[str]:
    for u in v:
        if not re.fullmatch(r"https?://[^\s]{3,2000}", u):
            raise ValueError(f"not an http(s) link: {u[:80]}")
    return v


class ContributorChoice(BaseModel):
    credit: Credit = "named"
    pseudonym: Optional[str] = Field(None, max_length=60)
    confidentiality: Confidentiality = "public"
    submit: bool = False


class DisputeIn(ContributorChoice):
    story_id: str
    rev: int
    claim_id: str
    reason: str = Field(..., min_length=1, max_length=4000)
    what_is_wrong: str = Field("", max_length=4000)
    missing: str = Field("", max_length=4000)
    quotations: list[str] = Field(default_factory=list, max_length=20)
    urls: list[str] = Field(default_factory=list, max_length=20)
    _u = field_validator("urls")(_urls)


class TimelineEntry(BaseModel):
    date: str = Field(..., max_length=40)
    event: str = Field(..., max_length=1000)
    source: str = Field("", max_length=1000)
    unresolved: bool = False


class ReportIn(ContributorChoice):
    title: str = Field(..., min_length=1, max_length=200)
    primary_category: str
    areas: list[str] = Field(default_factory=list, max_length=10)
    places: list[str] = Field(default_factory=list, max_length=20)
    people_orgs: list[str] = Field(default_factory=list, max_length=40)
    questions: list[str] = Field(default_factory=list, max_length=40)
    allegations: list[str] = Field(default_factory=list, max_length=40)
    known_facts: list[str] = Field(default_factory=list, max_length=40)
    timeline: list[TimelineEntry] = Field(default_factory=list, max_length=200)
    urls: list[str] = Field(default_factory=list, max_length=40)
    _u = field_validator("urls")(_urls)


class EvidenceIn(BaseModel):
    kind: Literal["url", "quote", "file"]
    url: Optional[str] = None
    quote: Optional[str] = Field(None, max_length=4000)
    note: str = Field("", max_length=2000)
    confidentiality: Confidentiality = "public"
    filename: Optional[str] = Field(None, max_length=200)
    content_type: Optional[str] = None
    size: Optional[int] = None


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class AppealIn(BaseModel):
    reason: str = Field(..., min_length=10, max_length=4000)


class MoveIn(BaseModel):
    to: str
    reason: str = Field(..., min_length=3, max_length=4000)
    outcome: Optional[str] = None
    public_explanation: Optional[str] = Field(None, max_length=4000)
    internal_note: Optional[str] = Field(None, max_length=4000)


class AppleIn(BaseModel):
    identity_token: str
    display_name: Optional[str] = Field(None, max_length=60)


class DevIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)


class MeIn(BaseModel):
    display_name: Optional[str] = Field(None, max_length=60)


# --- the app ---------------------------------------------------------------------------------
def create_app(settings: Settings | None = None) -> FastAPI:
    S = settings or Settings()
    pub = Publication(S.exports)
    store = Store(S.db)
    S.uploads.mkdir(parents=True, exist_ok=True)
    dev_auth = auth.dev_auth_enabled()

    app = FastAPI(title="BBW API", version="1.0", docs_url="/api/v1/docs", openapi_url="/api/v1/openapi.json")
    app.state.store, app.state.pub, app.state.settings = store, pub, S
    origins = [o for o in os.environ.get("BBW_CORS_ORIGINS", "").split(",") if o]
    if origins:
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"], allow_headers=["Authorization"])

    # --- who is calling ------------------------------------------------------------------------
    def current_user(authorization: str | None = Header(None)) -> dict | None:
        if not authorization or not authorization.startswith("Bearer "):
            return None
        return store.session_user(authorization[7:])

    def signed_in(user=Depends(current_user)) -> dict:
        if not user:
            raise HTTPException(401, "sign in required")
        return user

    def editor(user=Depends(signed_in)) -> dict:
        if user["role"] != "editor":
            raise HTTPException(403, "editors only")
        return user

    # --- helpers -------------------------------------------------------------------------------
    def credit_display(s: dict, users_name: str | None) -> str:
        if s["credit"] == "named":
            return users_name or "A named contributor"
        if s["credit"] == "pseudonymous":
            return s.get("pseudonym") or "A pseudonymous contributor"
        return "A confidential source"

    def owner_view(s: dict) -> dict:
        """What a contributor sees of their own submission: progress, public explanations and
        editors' questions; never internal notes or who on the desk decided."""
        out = {k: s[k] for k in ("id", "kind", "status", "outcome", "story_id", "rev", "claim_id", "claim_text",
                                 "credit", "pseudonym", "confidentiality", "payload", "public_explanation",
                                 "appeals", "created_at", "updated_at")}
        out["status_text"] = STATUS_TEXT[s["status"]]
        out["history"] = [{"status": d["to_status"], "status_text": STATUS_TEXT[d["to_status"]], "outcome": d["outcome"],
                           "explanation": d["public_explanation"], "by": "you" if d["actor_role"] == "contributor" else
                           ("automatic checks" if d["actor_role"] == "system" else "BBW editors"), "t": d["t"]}
                          for d in store.decisions(s["id"])]
        out["clarifications"] = [{"kind": c["kind"], "from": "you" if c["author_role"] == "contributor" else "BBW editors",
                                  "text": c["text"], "t": c["t"]} for c in store.clarifications(s["id"])]
        out["evidence"] = [evidence_view(e) for e in store.evidence(s["id"])]
        return out

    def evidence_view(e: dict) -> dict:
        return {k: e[k] for k in ("id", "kind", "url", "quote", "note", "confidentiality", "filename",
                                  "content_type", "size", "sha256", "scan_status", "created_at")} | {
            "uploaded": e["kind"] != "file" or bool(e["stored_name"])}

    def public_view(s: dict) -> dict:
        u = store.one("SELECT display_name FROM users WHERE id=?", s["user_id"])
        last = next((d for d in reversed(store.decisions(s["id"])) if d["to_status"] == "published"), None)
        return {"id": s["id"], "kind": s["kind"], "story_id": s["story_id"], "rev": s["rev"], "claim_id": s["claim_id"],
                "claim_text": s["claim_text"], "outcome": s["outcome"], "explanation": s["public_explanation"],
                "contributor": credit_display(s, (u or {}).get("display_name")), "published_at": last and last["t"]}

    def own(sid: str, user: dict, kind: str | None = None) -> dict:
        s = store.submission(sid)
        if not s or (kind and s["kind"] != kind) or (s["user_id"] != user["id"] and user["role"] != "editor"):
            raise HTTPException(404, "no such submission")
        return s

    def check_registry(category: str | None, areas: list[str]):
        if category and category not in {c["id"] for c in pub.categories()}:
            raise HTTPException(422, f"unknown subject: {category}")
        known = {a["id"] for a in pub.areas()}
        bad = [a for a in areas if a not in known]
        if bad:
            raise HTTPException(422, f"unknown area: {bad[0]}")

    def dispute_fields(body: DisputeIn) -> dict:
        claim = pub.claim(body.story_id, body.rev, body.claim_id)
        if not claim:
            raise HTTPException(422, "that claim does not exist in that revision of the story")
        return {"story_id": body.story_id, "rev": body.rev, "claim_id": body.claim_id, "claim_text": claim["text"]}

    def contributor_payload(body: BaseModel, drop: set[str]) -> dict:
        return body.model_dump(exclude=drop | {"credit", "pseudonym", "confidentiality", "submit"})

    def submit(s: dict, user: dict):
        if s["status"] != "draft":
            raise HTTPException(409, "already submitted")
        if store.submitted_since(user["id"], 86400) >= S.max_per_day:
            raise HTTPException(429, f"at most {S.max_per_day} submissions a day")
        if s["kind"] == "dispute":
            dup = store.open_duplicate(user["id"], s["story_id"], s["claim_id"], s["id"])
            if dup:
                raise HTTPException(409, f"you already have an open dispute on this claim ({dup['id']}); add evidence to it instead")
        store.move(s["id"], actor=user["id"], role="contributor", to="submitted", reason="sent by the contributor")
        flags = automated_checks(s)
        store.move(s["id"], actor="system", role="system", to="initial_checks", reason="automatic checks run")
        if not flags:
            store.move(s["id"], actor="system", role="system", to="editorial_review",
                       reason="automatic checks found nothing for a person to look at first")

    def automated_checks(s: dict) -> list[str]:
        """Cheap checks that route a submission to a person; they never reject or publish."""
        p = s["payload"]
        text = json.dumps(p, ensure_ascii=False)
        flags = []
        if s["kind"] == "dispute" and len(p.get("reason", "")) < 20:
            flags.append(("too_short", "the reason is under 20 characters"))
        if any(r.search(text) for r in PERSONAL_DATA):
            flags.append(("personal_data", "contains what looks like an email address or phone number"))
        if s["kind"] == "report" and p.get("allegations"):
            flags.append(("allegations", "allegations about people or organisations: defamation and privacy review"))
        if s["confidentiality"] != "public" or s["credit"] == "confidential":
            flags.append(("confidential", "restricted material or a confidential source"))
        for name, detail in flags:
            store.moderate(s["id"], name, "needs_person", detail)
        store.moderate(s["id"], "links", "ok", f"{len(p.get('urls', []))} http(s) links")
        return [f[0] for f in flags]

    def handoff(s: dict):
        """Pass a submission to the newsroom as untrusted input: what was claimed and the material
        offered, without the contributor's identity. The newsroom's agents treat it as a lead."""
        S.inbox.mkdir(parents=True, exist_ok=True)
        item = {"untrusted": True, "submission": s["id"], "kind": s["kind"], "story_id": s["story_id"], "rev": s["rev"],
                "claim_id": s["claim_id"], "claim_text": s["claim_text"], "payload": s["payload"],
                "evidence": [{k: e[k] for k in ("id", "kind", "url", "quote", "note", "sha256", "content_type")}
                             for e in store.evidence(s["id"]) if e["confidentiality"] == "public"]}
        (S.inbox / f"{s['id']}.json").write_text(json.dumps(item, indent=1, ensure_ascii=False))

    def sign(eid: str, exp: int) -> str:
        return hmac.new(S.upload_secret, f"{eid}.{exp}".encode(), hashlib.sha256).hexdigest()[:32]

    # --- reading -------------------------------------------------------------------------------
    @app.get("/api/v1/health")
    def health():
        return {"ok": True, "exports": S.exports.is_dir(), "dev_auth": dev_auth}

    @app.get("/api/v1/stories")
    def stories(category: str | None = None, area: str | None = None, source: str | None = None,
                status: str | None = None, since: str | None = None, queue: bool = True,
                limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)):
        items = pub.feed(category, area, source, status, since, include_queue=queue)
        page = items[offset:offset + limit]
        return {"items": page, "total": len(items), "next_offset": offset + limit if offset + limit < len(items) else None}

    @app.get("/api/v1/stories/{sid}")
    def story(sid: str):
        s = pub.story(sid)
        if not s:
            raise HTTPException(404, "no such story")
        return s

    @app.get("/api/v1/stories/{sid}/disputes")
    def story_disputes(sid: str):
        return {"items": [public_view(s) for s in store.published_disputes(sid)]}

    @app.get("/api/v1/categories")
    def categories():
        return {"items": pub.categories()}

    @app.get("/api/v1/regions")
    def regions():
        return {"items": pub.areas()}

    @app.get("/api/v1/sources")
    def sources():
        return {"items": pub.sources()}

    @app.get("/api/v1/investigations")
    def investigations():
        return {"items": pub.investigations()}

    @app.get("/api/v1/investigations/{iid}")
    def investigation(iid: str):
        i = pub.investigation(iid)
        if not i:
            raise HTTPException(404, "no such investigation")
        return i

    @app.get("/api/v1/search")
    def search(q: str = Query(..., min_length=2, max_length=200), limit: int = Query(20, ge=1, le=50)):
        return {"items": pub.search(q, limit)}

    # --- accounts ------------------------------------------------------------------------------
    @app.post("/api/v1/auth/apple")
    def auth_apple(body: AppleIn):
        try:
            sub = auth.verify_apple(body.identity_token)
        except auth.AuthError as e:
            raise HTTPException(401, str(e))
        u = store.user_for(apple_sub=sub, display_name=body.display_name)
        token, exp = store.new_session(u["id"])
        return {"token": token, "expires_at": exp, "user": me_view(u)}

    @app.post("/api/v1/auth/dev")
    def auth_dev(body: DevIn):
        if not dev_auth:
            raise HTTPException(404, "not found")
        u = store.user_for(dev_name=body.name, display_name=body.name)
        token, exp = store.new_session(u["id"], days=1)
        return {"token": token, "expires_at": exp, "user": me_view(u)}

    @app.post("/api/v1/auth/signout")
    def signout(authorization: str | None = Header(None), user=Depends(signed_in)):
        store.end_session(authorization[7:])
        return {"ok": True}

    def me_view(u):
        return {"id": u["id"], "display_name": u["display_name"], "role": u["role"]}

    @app.get("/api/v1/me")
    def me(user=Depends(signed_in)):
        return me_view(user)

    @app.patch("/api/v1/me")
    def me_update(body: MeIn, user=Depends(signed_in)):
        store.set_display_name(user["id"], body.display_name)
        return me_view(store.one("SELECT * FROM users WHERE id=?", user["id"]))

    @app.get("/api/v1/me/saved")
    def saved(user=Depends(signed_in)):
        out = []
        for r in store.saved(user["id"]):
            s = pub.story(r["story_id"]) or {}
            out.append({"story_id": r["story_id"], "saved_at": r["saved_at"],
                        "headline": s.get("headline") or (s.get("original") or {}).get("headline"),
                        "audit_status": s.get("audit_status"), "available": bool(s)})
        return {"items": out}

    @app.put("/api/v1/me/saved/{sid}")
    def save(sid: str, user=Depends(signed_in)):
        if not pub.story(sid):
            raise HTTPException(404, "no such story")
        store.save(user["id"], sid)
        return {"ok": True}

    @app.delete("/api/v1/me/saved/{sid}")
    def unsave(sid: str, user=Depends(signed_in)):
        store.unsave(user["id"], sid)
        return {"ok": True}

    @app.get("/api/v1/me/following")
    def following(user=Depends(signed_in)):
        return {"items": store.follows(user["id"])}

    def follow_target_ok(kind, target):
        return {"category": lambda: target in {c["id"] for c in pub.categories()},
                "area": lambda: target in {a["id"] for a in pub.areas()},
                "investigation": lambda: pub.investigation(target) is not None,
                "story": lambda: pub.story(target) is not None}[kind]()

    @app.put("/api/v1/me/following/{kind}/{target:path}")
    def follow(kind: str, target: str, user=Depends(signed_in)):
        if kind not in FOLLOW_KINDS or not follow_target_ok(kind, target):
            raise HTTPException(404, "nothing to follow there")
        store.follow(user["id"], kind, target)
        return {"ok": True}

    @app.delete("/api/v1/me/following/{kind}/{target:path}")
    def unfollow(kind: str, target: str, user=Depends(signed_in)):
        store.unfollow(user["id"], kind, target)
        return {"ok": True}

    @app.get("/api/v1/me/submissions")
    def my_submissions(user=Depends(signed_in)):
        return {"items": [{k: s[k] for k in ("id", "kind", "status", "outcome", "story_id", "claim_text", "updated_at")}
                          | {"status_text": STATUS_TEXT[s["status"]], "title": s["payload"].get("title")}
                          for s in store.user_submissions(user["id"])]}

    @app.get("/api/v1/me/notifications")
    def notifications(user=Depends(signed_in)):
        return {"items": store.notifications(user["id"])}

    # --- contributions -------------------------------------------------------------------------
    @app.post("/api/v1/disputes", status_code=201)
    def create_dispute(body: DisputeIn, user=Depends(signed_in)):
        f = dispute_fields(body)
        s = store.create_submission(kind="dispute", uid=user["id"], credit=body.credit, pseudonym=body.pseudonym,
                                    confidentiality=body.confidentiality,
                                    payload=contributor_payload(body, {"story_id", "rev", "claim_id"}), **f)
        if body.submit:
            submit(s, user)
        return owner_view(store.submission(s["id"]))

    @app.get("/api/v1/disputes/{sid}")
    def get_dispute(sid: str, user=Depends(current_user)):
        s = store.submission(sid)
        if s and s["kind"] == "dispute" and user and (s["user_id"] == user["id"] or user["role"] == "editor"):
            return owner_view(s)
        if s and s["kind"] == "dispute" and s["status"] == "published":
            return public_view(s)
        raise HTTPException(404, "no such dispute")

    @app.patch("/api/v1/disputes/{sid}")
    def edit_dispute(sid: str, body: DisputeIn, user=Depends(signed_in)):
        s = own(sid, user, "dispute")
        if s["status"] != "draft" or s["user_id"] != user["id"]:
            raise HTTPException(409, "only your own drafts can be edited")
        f = dispute_fields(body)
        if (f["story_id"], f["rev"], f["claim_id"]) != (s["story_id"], s["rev"], s["claim_id"]):
            raise HTTPException(409, "a dispute stays on the claim it was started on; start a new one instead")
        store.update_draft(sid, contributor_payload(body, {"story_id", "rev", "claim_id"}), body.credit, body.pseudonym, body.confidentiality)
        if body.submit:
            submit(store.submission(sid), user)
        return owner_view(store.submission(sid))

    @app.post("/api/v1/reports", status_code=201)
    def create_report(body: ReportIn, user=Depends(signed_in)):
        check_registry(body.primary_category, body.areas)
        s = store.create_submission(kind="report", uid=user["id"], credit=body.credit, pseudonym=body.pseudonym,
                                    confidentiality=body.confidentiality, payload=contributor_payload(body, set()))
        if body.submit:
            submit(s, user)
        return owner_view(store.submission(s["id"]))

    @app.get("/api/v1/reports/{sid}")
    def get_report(sid: str, user=Depends(signed_in)):
        return owner_view(own(sid, user, "report"))

    @app.patch("/api/v1/reports/{sid}")
    def edit_report(sid: str, body: ReportIn, user=Depends(signed_in)):
        s = own(sid, user, "report")
        if s["status"] != "draft" or s["user_id"] != user["id"]:
            raise HTTPException(409, "only your own drafts can be edited")
        check_registry(body.primary_category, body.areas)
        store.update_draft(sid, contributor_payload(body, set()), body.credit, body.pseudonym, body.confidentiality)
        if body.submit:
            submit(store.submission(sid), user)
        return owner_view(store.submission(sid))

    @app.post("/api/v1/submissions/{sid}/submit")
    def submit_draft(sid: str, user=Depends(signed_in)):
        s = own(sid, user)
        if s["user_id"] != user["id"]:
            raise HTTPException(403, "only the contributor can send it")
        submit(s, user)
        return owner_view(store.submission(sid))

    def add_evidence(sid: str, body: EvidenceIn, user: dict, kind: str):
        s = own(sid, user, kind)
        if s["user_id"] != user["id"]:
            raise HTTPException(403, "only the contributor adds evidence")
        if s["status"] in ("published", "closed", "decided"):
            raise HTTPException(409, "this submission is decided; ask for an appeal to add more")
        if body.kind == "url":
            _urls([body.url or ""])
            e = store.add_evidence(sid, user["id"], kind="url", url=body.url, note=body.note, confidentiality=body.confidentiality)
            return {"evidence": evidence_view(e)}
        if body.kind == "quote":
            if not body.quote:
                raise HTTPException(422, "quote is empty")
            e = store.add_evidence(sid, user["id"], kind="quote", quote=body.quote, note=body.note, confidentiality=body.confidentiality)
            return {"evidence": evidence_view(e)}
        if body.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"allowed types: {', '.join(ALLOWED_TYPES)}")
        if not body.size or body.size > S.max_upload:
            raise HTTPException(413, f"files up to {S.max_upload // (1024 * 1024)} MB")
        exp = int(time.time()) + 900
        e = store.add_evidence(sid, user["id"], kind="file", note=body.note, confidentiality=body.confidentiality,
                               filename=(body.filename or "upload")[:200], content_type=body.content_type,
                               size=body.size, scan_status="awaiting_upload",
                               upload_expires=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(exp)))
        token = f"{e['id']}.{exp}.{sign(e['id'], exp)}"
        return {"evidence": evidence_view(e), "upload_url": f"{S.public_base}/api/v1/uploads/{token}", "method": "PUT",
                "expires_in": 900}

    @app.post("/api/v1/disputes/{sid}/evidence", status_code=201)
    def dispute_evidence(sid: str, body: EvidenceIn, user=Depends(signed_in)):
        return add_evidence(sid, body, user, "dispute")

    @app.post("/api/v1/reports/{sid}/evidence", status_code=201)
    def report_evidence(sid: str, body: EvidenceIn, user=Depends(signed_in)):
        return add_evidence(sid, body, user, "report")

    @app.put("/api/v1/uploads/{token}")
    async def upload(token: str, request: Request):
        """A signed, single-use, 15-minute upload slot (the same contract as an object-store
        presigned URL, so storage can move without changing the app)."""
        try:
            eid, exp, sig = token.split(".")
            exp_i = int(exp)
        except ValueError:
            raise HTTPException(403, "bad upload link")
        if not hmac.compare_digest(sig, sign(eid, exp_i)) or exp_i < time.time():
            raise HTTPException(403, "upload link expired or invalid")
        e = store.evidence_item(eid)
        if not e or e["stored_name"]:
            raise HTTPException(403, "upload link already used")
        data = await request.body()
        if len(data) != e["size"] or len(data) > S.max_upload:
            raise HTTPException(413, "size does not match what was declared")
        magic = ALLOWED_TYPES[e["content_type"]]
        if magic and not any(data.startswith(m) for m in magic):
            raise HTTPException(415, "file contents do not match the declared type")
        if magic is None:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                raise HTTPException(415, "text files must be UTF-8")
        digest = hashlib.sha256(data).hexdigest()
        name = f"{eid}-{digest[:16]}"
        path = S.uploads / name
        path.write_bytes(data)
        os.chmod(path, 0o600)
        store.finish_upload(eid, len(data), digest, name, scan(path))
        return {"evidence": evidence_view(store.evidence_item(eid))}

    def scan(path: Path) -> str:
        """ClamAV when installed; otherwise the file stays 'unscanned' and editors cannot open it."""
        if not shutil.which("clamscan"):
            return "unscanned"
        r = subprocess.run(["clamscan", "--no-summary", str(path)], capture_output=True, timeout=120)
        if r.returncode == 1:
            path.unlink(missing_ok=True)
            return "infected"
        return "clean" if r.returncode == 0 else "scan_failed"

    @app.post("/api/v1/submissions/{sid}/clarifications", status_code=201)
    def clarify(sid: str, body: TextIn, user=Depends(signed_in)):
        s = own(sid, user)
        if s["user_id"] != user["id"]:
            raise HTTPException(403, "editors ask questions at /editor")
        store.clarify(sid, user["id"], "contributor", "answer", body.text)
        return owner_view(store.submission(sid))

    @app.post("/api/v1/submissions/{sid}/appeal")
    def appeal(sid: str, body: AppealIn, user=Depends(signed_in)):
        s = own(sid, user)
        if s["user_id"] != user["id"]:
            raise HTTPException(403, "only the contributor can appeal")
        if s["status"] not in ("decided", "published", "closed") or s["appeals"] >= 2:
            raise HTTPException(409, "an appeal is possible after a decision, at most twice")
        store.move(sid, actor=user["id"], role="contributor", to="appealed", reason=body.reason)
        return owner_view(store.submission(sid))

    # --- editors (people, never software) ------------------------------------------------------
    @app.get("/api/v1/editor/queue")
    def queue(user=Depends(editor)):
        return {"items": [{k: s[k] for k in ("id", "kind", "status", "story_id", "claim_text", "updated_at")}
                          | {"title": s["payload"].get("title"), "flags": [m["check_name"] for m in store.moderation(s["id"])
                                                                        if m["result"] == "needs_person"]}
                          for s in store.queue()]}

    @app.get("/api/v1/editor/submissions/{sid}")
    def editor_view(sid: str, user=Depends(editor)):
        s = store.submission(sid)
        if not s:
            raise HTTPException(404, "no such submission")
        return s | {"decisions": store.decisions(sid), "moderation": store.moderation(sid),
                    "clarifications": store.clarifications(sid), "evidence": [evidence_view(e) for e in store.evidence(sid)]}

    @app.post("/api/v1/editor/submissions/{sid}/move")
    def move(sid: str, body: MoveIn, user=Depends(editor)):
        s = store.submission(sid)
        if not s:
            raise HTTPException(404, "no such submission")
        if s["user_id"] == user["id"]:
            raise HTTPException(403, "editors cannot decide their own submissions")
        if body.to not in EDITOR_MOVES.get(s["status"], set()):
            raise HTTPException(409, f"cannot go from {s['status']} to {body.to}")
        if body.to == "decided" and body.outcome not in OUTCOMES:
            raise HTTPException(422, f"a decision needs an outcome: {', '.join(OUTCOMES)}")
        if body.to == "published" and not (body.public_explanation or s["public_explanation"]):
            raise HTTPException(422, "publishing needs a public explanation")
        if body.to == "closed" and s["status"] != "decided" and not body.outcome:
            body.outcome = "rejected"
        store.move(sid, actor=user["id"], role="editor", to=body.to, reason=body.reason, outcome=body.outcome,
                   public_explanation=body.public_explanation, internal_note=body.internal_note)
        if body.to == "evidence_assessment":
            handoff(store.submission(sid))
        return editor_view(sid, user)

    @app.post("/api/v1/editor/submissions/{sid}/questions", status_code=201)
    def ask(sid: str, body: TextIn, user=Depends(editor)):
        s = store.submission(sid)
        if not s:
            raise HTTPException(404, "no such submission")
        store.clarify(sid, user["id"], "editor", "question", body.text)
        store.notify(s["user_id"], sid, f"BBW editors have a question about {sid}")
        return {"ok": True}

    @app.get("/api/v1/editor/evidence/{eid}/file")
    def evidence_file(eid: str, user=Depends(editor)):
        e = store.evidence_item(eid)
        if not e or not e["stored_name"]:
            raise HTTPException(404, "no file")
        if e["scan_status"] != "clean":
            raise HTTPException(423, f"file is {e['scan_status']}; it opens only after a clean malware scan")
        return FileResponse(S.uploads / e["stored_name"], media_type="application/octet-stream", filename=e["filename"])

    return app
