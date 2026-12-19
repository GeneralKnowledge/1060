# BBW API v1

One contract for the website, the iPhone app and, later, community tools. The newsroom
writes it as static JSON (`site/api/`, copied to `web/content/api/` for the website); any
web host can serve it, and the app reads the same files over HTTPS. No client talks to the
newsroom directly. The website is a client of this API like the app; it reads nothing else.

| Path | What | Schema |
|---|---|---|
| `api/stories.json` | Every story the newsroom knows, checked or waiting, with audit status and (provisional) subject and areas | `schema/stories.schema.json` |
| `api/articles.json` | Published analyses, newest first (summary) | `schema/articles.schema.json` |
| `api/articles/<id>.json` | One analysis: classification, original (headline, link, short excerpts only), BBW version, claims, findings with Skeptic verdicts, evidence with provenance, audit trail and model usage | `schema/article.schema.json` |
| `api/investigations.json` | Investigations: a question over one or more published analyses | `schema/investigations.schema.json` |
| `api/registry.json` | Subjects, areas and sources (with permissions); clients build navigation from it | `schema/registry.schema.json` |
| `api/fairness.json`, `api/own-goals.json` | Problems, credits, overturns; BBW's own changes of mind | (simple) |

Rules
- **Stable ids.** Story and article ids are hashes of the canonical URL; claim ids (`c1`...) and
  finding ids (`f1`...) are stable within an article revision. Disputes will point at
  `article id + revision + claim id`, so a dispute keeps meaning after a new revision.
- **Additive changes only within v1.** New fields may appear; no field changes meaning or
  disappears. A breaking change is v2 under a new path.
- **Public-safe by construction.** No full original text ever appears; excerpts are at most 30
  words and 10% of the article (gate G8).
- **Demonstrations are marked** (`demo: true`) on every object that is fictional.
- Status vocabularies and their colours are in `design/tokens.json` (`status`), shared by all clients.

The test suite builds the demo and validates every file against these schemas.

## Next (not built): community endpoints

Disputes and evidence submissions need a write path, so they cannot be static files. Plan:
a small authenticated service that only **queues** submissions (`POST /v1/disputes`,
`POST /v1/submissions`); the newsroom pulls the queue and runs each item through the existing
agents as untrusted input; results come back as public JSON in this API (`api/disputes/<id>.json`).
See `docs/COMMUNITY.md`.
