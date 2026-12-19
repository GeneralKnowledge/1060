# BBW: British Broadcasting Watch

An autonomous, evidence-driven newsroom auditor with a parody front end, for UK
news across twelve subjects and the four nations. It discovers BBC stories, breaks them into claims, gathers independent
evidence, audits the reporting on six assessments, lets a Skeptic agent try to
overturn every finding, writes a neutral BBW version in its own words, checks it
with mechanical gates, and publishes the result with a full audit trail.

Independent parody watchdog: not affiliated with the BBC. See
[docs/METHOD.md](docs/METHOD.md) for the method and the rules.

```bash
python3 -m venv .venv && .venv/bin/pip install trafilatura langgraph langgraph-checkpoint-sqlite pytest jsonschema
.venv/bin/python -m pytest -q tests            # 39 tests: fictional stories end to end, gates, registries, robots, Claude backend (fake SDK); no network
.venv/bin/python -m bbw scout --requested       # a run you asked for: discover + archive (robots.txt: BBW-research, Claude-User)
.venv/bin/python -m bbw sources --probe         # are the evidence sources reachable, do their searches work
BBW_BACKEND=openai BBW_LLM_URL=http://127.0.0.1:8080/v1 .venv/bin/python -m bbw analyse 3
.venv/bin/python -m bbw loop 300                # the newsroom, every 5 minutes
N=1 ./run_bbw.sh                                # laptop: Bonsai-9B on real stories (private pilot)
```

Model backends, chosen explicitly with `BBW_BACKEND`: `openai` (bonsai_serve,
llama-server), `anthropic` (Claude through the official SDK; optional) or `file` (a
prompt/answer mailbox: the run pauses until an answer file exists, then resumes from
its LangGraph checkpoint). Every backend gets the same prompts and the same gates.

```bash
.venv/bin/pip install anthropic                          # only if you want Claude
export ANTHROPIC_API_KEY=...                             # read from the environment only
BBW_BACKEND=anthropic BBW_CLAUDE_MODEL=claude-opus-5-5 BBW_CLAUDE_EFFORT=medium .venv/bin/python -m bbw analyse 1
.venv/bin/python -m bbw usage                            # tokens and estimated cost per backend, agent, story
```

Claude settings: `BBW_CLAUDE_MAX_TOKENS` (16000), `BBW_CLAUDE_TIMEOUT` (300 s),
`BBW_CLAUDE_RETRIES` (2, with backoff, by the SDK), `BBW_MAX_COST_USD_PER_STORY`
(2.00; the story stops and is recorded as failed when reached). Fallback is never
automatic: `BBW_FALLBACK=openai` (or `anthropic`) names a second backend that answers
only when the first one has a technical failure (connection, timeout, server error
after retries). A weak, refused or invalid answer is not a technical failure: it is
recorded and fails the gates. `BBW_CLAUDE_REFUSAL_FALLBACK=1` lets the API answer a
refused request with another Claude model (off by default; the answering model is
recorded either way).

Registries (edit these, not code): `bbw/data/categories.json` (12 subjects and their
subtopics), `bbw/data/geography.json` (UK-wide, the four nations, regions),
`bbw/data/sources.json` (every source, its role and what BBW may do with it; the BBC UK feed
and the four nation feeds are enabled; subject feeds are registered but off). The website builds its navigation
and subject and region pages from the copy the newsroom exports (`api/registry.json`).

The frozen Bonsai-vs-Claude benchmark is in `bench/` (spec, runner, scorer). It has
not been run; the runner refuses without `--approved-by`. Originals and evidence live in `store/` (private,
git-ignored); the public site never shows more than short excerpts.

Borrowed: Trafilatura (Apache-2.0) for extraction, LangGraph (MIT) for the
workflow, FEVER labels (Supported / Refuted / Not Enough Info) for claims,
narrative roles after Frermann et al. 2023 for framing.
