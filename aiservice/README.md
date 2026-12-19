# aiservice: the shared AI service client

One way for every 1060 project (Broadcast, Research Workbench, BBW, and later others) to call a model: shared
profiles, readiness checks, OpenAI-compatible requests, structured output, tool calls, and one usage/error record per
call. Standard library only (Python 3.11+). It holds no app logic: no newsroom, broadcast or Workbench rules.

```python
from aiservice import ModelClient, JsonlSink, Tool, get_profile, check_ready

prof = get_profile("laptop-9b")                       # config/ai_profiles.toml, $AI_PROFILE, or built-ins
assert check_ready(prof)["ready"]
client = ModelClient(prof, sink=JsonlSink("runs/ai_calls.jsonl"))

r = client.chat(messages, schema=MY_SCHEMA, max_tokens=600, tags={"app": "bbw", "role": "reader"})
r.data, r.usage.completion_tokens, r.record.call_id

r = client.chat(messages, tools=[Tool("search", "Search the corpus", PARAMS)])
for call in r.tool_calls:                             # validated against each tool's schema; nothing is run here
    ...call.name, call.arguments, call.errors
```

```
python -m aiservice profiles
python -m aiservice ready --profile laptop-9b [--probe] [--json]     # exit 0 when ready
python -m aiservice summary runs/ai_calls.jsonl                       # calls, errors by kind, tokens, cost per profile
```

## What is in this stage

| Part | File | Notes |
|---|---|---|
| Profiles | `profiles.py` | TOML (`config/ai_profiles.example.toml`), built-ins `local-serve`, `local-llama`. Keys only by variable name; a key in the file is refused. `server = serve \| llama \| generic` says which extensions may be sent. |
| Readiness | `readiness.py` | `/health` + `/models` (+ `--probe`: one 8-token answer and one schema answer). Capabilities reported as verified / unsupported (server refused) / probe_failed (taken but not demonstrated) / endpoint_only / unverified, never assumed. |
| Requests | `client.py` | `/v1/chat/completions`, thinking off by default, activity/1.0 fields only to `server = "serve"`. Retries only after technical failures. |
| Structured output | `structured.py` | Schema sent to the server AND checked here. Errors: `length` (cut off), `invalid_json`, `schema_mismatch`. A schema with keywords the client can't check (`pattern`, `format`, `$ref`...) is refused unless `partial_schema=True`, which records `validation = "partial"` and the unchecked keywords. Optional single repair turn, never for a cut-off. |
| Tool calls | `tools.py` | Reads `message.tool_calls` (llama-server) and `<tool_call>` text in Qwen3.5 XML or JSON form (serve.py). Validates arguments; unknown tools and bad arguments come back as errors. |
| Records | `records.py` | `aiservice.call/1`: one per call, success or failure; tokens, cost estimate, latency, attempts, error kind, validation level, request ids, prompt sha256. No prompt or answer text (opt-in `transcript_path` for that). `JsonlSink` writes each line under an exclusive flock, so lines never interleave across processes (stress test: 8 processes, records over 1 MB). |
| Errors | `errors.py` | One `AIServiceError` with a `kind`; `technical` is true only for connection, timeout, server_busy, server_error. |

Later stages, each to be implemented and verified against serve.py before anyone relies on it: streaming,
cancellation (`POST /v1/cancel`), Anthropic fallback (`kind = "anthropic"` is refused until then).

## What was checked against serve.py (2026-12-19, Workbench branch f66d748, CPU emulator)

`tests/aiservice/test_serve_py.py` starts the real serve.py with its own selftest engine emulator, in the default mode
and with `--agents 2 --agent-policy`. Found:

- `/health` answers `ok` as soon as HTTP is up, so readiness also needs `/models`.
- `request_id` is echoed only with `--agent-policy`; without it the client records `server_request_id = None`.
- `POST /v1/cancel` exists in both modes but answers `unknown` for every id unless `--agents N --agent-policy`. That
  proves the route, not cancelling: reported as `endpoint_only`. Real cancel = a later stage.
- Without `--agent-policy`, `request_id` echo is reported `unsupported` (not echoed in that mode).
- serve.py renders `tools` into the chat template but does not parse calls: they arrive as text. The client parses them.
- A malformed activity field (e.g. `rank: 99`) is a 400, mapped to `invalid_request` (not retried, no fallback).
- The served model id is the GGUF file name; a profile's `model` that differs is accepted when one model is served
  (with a warning).

The GPU engine itself was not run: model behaviour (e.g. whether the 9B emits valid tool calls) is not covered here.

## Consumers

`adapters/` holds drop-in shims with each consumer's current call shape. `tests/aiservice/test_adapters.py` runs each
consumer's OWN code, read-only at the commit pinned in `tests/aiservice/consumers.json`, and the shim against the same scripted answers, and compares request
bodies and results. The consumer branches are not changed; switching one over is that consumer's own PR.

| Consumer | Current code | Shim | Result |
|---|---|---|---|
| BBW (PR 58) | `bbw/bbw/llm.py` OpenAIBackend | `adapters/bbw.py` | identical bodies; 2 deliberate differences below |
| Research Workbench (PR 55) | `experiments/workbench/brain.py` Client | `adapters/workbench.py` | identical bodies and results; errors raise `AIServiceError` instead of `HTTPError` (Workbench catches any Exception) |
| Broadcast (PR 57) | `experiments/broadcast/sources/commentary.py` | `adapters/broadcast.py` | identical body and line |

BBW differences, both fixes rather than regressions: BBW's backend treats any HTTP error, including a 400, as
technical (so a malformed request would go to `BBW_FALLBACK`, against BBW's own rule); and after a cut-off retry it
reports only the last attempt's tokens.

## Tests

```
python3 tests/aiservice/consumers.py --fetch  # the pinned consumer commits (BBW, Workbench, Broadcast, serve.py)
python3 -m pytest -q tests/aiservice          # 48 tests, ~25 s, CPU only
python3 tests/aiservice/consumers.py --repin  # move the pins to the consumers' current tips (review the diff)
```
Every run ends with a line saying how many consumer integration tests passed or were skipped. A pinned commit missing
from the clone skips those tests locally but FAILS them with `AISERVICE_REQUIRE_CONSUMERS=1`, which the
`aiservice` GitHub Actions workflow sets after fetching the pins (Python 3.12: BBW's own code needs it; aiservice
itself runs on 3.11+).
