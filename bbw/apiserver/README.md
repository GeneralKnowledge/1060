# BBW API service

One service for the website, the iPhone app and community contributions (`api/API.md`).

- **Public reads** (`/api/v1/stories`, `/stories/{id}`, `/categories`, `/regions`, `/sources`,
  `/investigations`, `/search`, `/stories/{id}/disputes`) serve the newsroom's published JSON
  exports and nothing else. The newsroom's database, original texts, prompts and unpublished
  evidence are never reachable from here. Files are re-read when they change, so a correction
  reaches every client at once.
- **Contributions** (accounts, saved, following, disputes, reports, evidence, clarifications,
  appeals) live in a separate store (`runs/community/community.db`, SQLite behind `Store`, so it
  can move to PostgreSQL). Every status change is an appended decision with a reason.
- **Editors** (`/api/v1/editor/...`) are people with the editor role, granted only from the
  command line. Software cannot publish: automatic checks only route a submission to a person.
  When an editor sends a submission to evidence assessment, it is written to
  `runs/community/inbox/` for the newsroom as untrusted input, without the contributor's identity.
  (The newsroom does not read that inbox yet.)

```bash
pip install fastapi uvicorn pyjwt[crypto]
BBW_DEV_AUTH=1 python -m apiserver serve          # dev sign-in on, http://127.0.0.1:8077/api/v1/docs
python -m apiserver users
python -m apiserver grant-editor u_1234abcd
```

| Setting | Default | |
|---|---|---|
| `BBW_API_EXPORTS` | `web/content/api` | the newsroom's public JSON |
| `BBW_COMMUNITY_DB` | `runs/community/community.db` | community store |
| `BBW_UPLOAD_DIR` | `runs/community/uploads` | private uploads (mode 600, never served publicly) |
| `BBW_APPLE_CLIENT_ID` | (none) | the app's bundle id; Sign in with Apple is off without it |
| `BBW_DEV_AUTH=1` | off | name-only sign-in for development; refused when `BBW_ENV=production` |
| `BBW_UPLOAD_SECRET` | random per start | signs upload links |
| `BBW_MAX_UPLOAD_MB`, `BBW_MAX_SUBMISSIONS_PER_DAY` | 10, 10 | limits |

Uploads: the app asks for a slot (`POST /disputes/{id}/evidence` with `kind: file`, type and size)
and gets a signed, single-use, 15-minute `PUT` link, the same contract as an object-store
presigned URL. Allowed: PDF, PNG, JPEG, UTF-8 text and CSV, checked by content. Files are scanned
with ClamAV when it is installed; an unscanned file cannot be opened even by editors.

Not built yet: the editors' screen (the endpoints exist), push notifications (stored in-app
notifications only), the newsroom reading the inbox, deployment. Before unrestricted public
submissions: moderation staffing, defamation and privacy review, backups, a production database
decision.
