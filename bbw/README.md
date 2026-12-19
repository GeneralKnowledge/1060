# BBW: British Broadcasting Watch

An autonomous, evidence-driven newsroom auditor with a parody front end. It
discovers BBC UK News stories, breaks them into claims, gathers independent
evidence, audits the reporting on six assessments, lets a Skeptic agent try to
overturn every finding, writes a neutral BBW version in its own words, checks it
with mechanical gates, and publishes the result with a full audit trail.

Independent parody watchdog: not affiliated with the BBC. See
[docs/METHOD.md](docs/METHOD.md) for the method and the rules.

```bash
python3 -m venv .venv && .venv/bin/pip install trafilatura langgraph langgraph-checkpoint-sqlite pytest
.venv/bin/python -m pytest -q tests            # end-to-end on a fictional story, no network
.venv/bin/python -m bbw scout                   # discover + archive (robots.txt respected)
BBW_BACKEND=openai BBW_LLM_URL=http://127.0.0.1:8080/v1 .venv/bin/python -m bbw analyse 3
.venv/bin/python -m bbw loop 300                # the newsroom, every 5 minutes
./run_bbw.sh                                    # laptop: Bonsai-9B on 3 real stories
```

Model backends: `openai` (bonsai_serve, llama-server) or `file` (a prompt/answer
mailbox: the run pauses until an answer file exists, then resumes from its
LangGraph checkpoint). Originals and evidence live in `store/` (private,
git-ignored); the public site never shows more than short excerpts.

Borrowed: Trafilatura (Apache-2.0) for extraction, LangGraph (MIT) for the
workflow, FEVER labels (Supported / Refuted / Not Enough Info) for claims,
narrative roles after Frermann et al. 2023 for framing.
