# Shared contracts (S0 of the integration plan)

Standardise the interfaces, not the implementations. Each track stays independently testable; these contracts
are what lets them cooperate. Nothing here changes an engine, a default or a running application.

| Contract | Standardises | Must not |
|---|---|---|
| `activity/1.0` | request metadata, `request_id`, `POST /v1/cancel`, the request lifecycle, the activity record | decide what an entity should think about |
| `tool/1.0` | proposals, permissions, operation approvals, execution results, the audit record | grant authority to a model |
| `memory/1.0` | typed items with mandatory provenance and supersession | force one physical database (one store per device, no sync yet) |
| `capability/1.0` | what a model can do now, dated and versioned | promise a capability indefinitely |
| `eval/1.0` | split classification: exact / near_tie / genuine, from real trajectories | decide acceptability (the Tier 1-3 quality gates are a separate layer that consumes these records) |
| `common/1.0` | identifiers (`req_`, `act_`, `call_`, `apr_`, `grant_`, `aud_`, `mem_` ...), times, actors, the shared activity class list | |

The multi-column GPU pass is the fifth integration point of the plan, but it is an execution and telemetry
convention inside the engine, not a wire contract, so it has no schema here.

## One activity lifecycle

```
Producers: chat · Memory Steward · Discord resident · multimodal · tools · phone
   │  activity (act_…): class, priority, rank, deadline, pausable, state, cancel reason
   ▼
Requests (req_…) with optional metadata ─► scheduler: interactive / background,
   │                                        state-aware admission, pausing, fairness, telemetry
   ▼                                        POST /v1/cancel {request_id} -> completed | accepted | too_late | unknown
Lifecycle events: queued → admitted → (paused ⇄ resumed)* → first_token → finished (exactly once, with a reason)
   ▼
Engines by capability profile: Bonsai no-CUDA, fork, CPU ternc, phone, remote
```

- Absent metadata means exactly today's behaviour.
- Cancellation is its own operation on a `request_id`; a cancel handle is never a request's identity (a body
  field `cancel` is refused).
- A scheduler cancel never rolls back an external action. Tool executions have their own lifecycle and say what is
  known about their effect (`effect_status`: none / not_applied / applied / unknown); a cancel after submission is
  `unknown`, never `not_applied`.

## Tool authority in one paragraph

A **permission** is a standing grant by a person for a tool or a capability (optionally one target host). An
**operation approval** is one person's yes to one `call_id` with one `args_sha256`, consumed by one execution: it
never covers another call, another argument set, or a second run of the same call. **Execution** records what ran and
what it did, and every step goes into a hash-chained **audit** record. A tool's `approval` field says which applies:
`never` (its needs' grants suffice), `first_use` (the first call asks for a standing grant for this tool), `always`
(every operation needs its own approval). Which consequential tools declare `always` (ban, delete, spend) is the tool
owner's decision; the schema only refuses unguarded ones (an experimental tool that changes anything without `always`,
or a tool that changes what others see with `never` and no granted capability). `skills_request`-style asks create a
pending `skill_request`, never a grant.

## Files

| File | What |
|---|---|
| `schemas/*.schema.json` | the contracts (a JSON Schema subset both languages implement; other keywords are refused) |
| `reference.py` | the rules a schema can't express: hashing, `Authority`, `CancelBook`, audit chains, eval rule, freshness |
| `make_fixtures.py` | writes `fixtures/` (73 schema cases labelled valid / invalid / denied / pending_approval / cancel / failure, 9 scenarios with pinned answers) |
| `validator.py` | stdlib checker for the subset |
| `tests/test_conformance.py` | Python conformance |
| `serve_absent_fields.py` | server self-test: plain requests without metadata give identical engine commands and responses to a baseline serve.py |
| `VERSIONS.json`, `stamp_versions.py` | contract versions and hashes |
| `sync_to_ixos.sh` | copies schemas, fixtures and VERSIONS.json into ixOS `examples/relay/entity/entity-core/contracts/` for the Rust tests |

## Running

```bash
cd experiments/contracts
python3 -m unittest discover -s tests                      # Python conformance (~0.1 s)
python3 serve_absent_fields.py --baseline origin/claude/project-thread-gkdu7e --candidate WORKTREE   # ~1 min, CPU only
# Rust (ixOS checkout): ./sync_to_ixos.sh <ixos>; cd <ixos>/examples/relay/entity && cargo test -p entity-core --test contracts
```

## Versioning

- Each contract is versioned on its own (`name/MAJOR.MINOR`), independently of any application release.
- MINOR: a new optional field consumers may ignore. MAJOR: anything else (a new required field, a new enum value, a
  changed meaning).
- A schema whose bytes change without a version bump fails `stamp_versions.py` and both test suites. To change one:
  edit the schema and its title, bump `version` in `VERSIONS.json`, update cases in `make_fixtures.py`, run
  `make_fixtures.py` and `stamp_versions.py --write`, make Python **and** Rust conformance pass (sync to ixOS),
  then tell the owning threads.
- Owners: the integration thread owns the fixtures, `common` and versioning; domain owners maintain their schemas
  (scheduler: activity request fields and cancel; EAS: the activity record; tool runtime with the iPhone entity:
  tool; Memory Steward: memory; integration with the iPhone entity: capability; integration: eval).

## Conformance of existing branches (2026-12-12, read, not merged)

| Where | Finding | Owner |
|---|---|---|
| qzjcry `serve.py` | Cancel answers `{"cancelled", "state"}`; contract wants `{request_id, result, state_before}` with `too_late` for finished requests (now 404) | scheduler |
| qzjcry `serve.py` | Generated ids are `req-<hex>`; contract prefix is `req_` | scheduler |
| qzjcry `--agent-policy` | With no metadata, the first request goes to agent 1 instead of agent 0 (responses identical, engine commands differ): absent fields don't yet keep the old slot choice | scheduler |
| 7nxflw / PR 31 | JSON requests send `GEN C` where gkdu7e sends `GEN S` (responses identical on the fake engine); identical output on the real model must come from PR 31's own run | tool runtime / PR 31 |
| PR 38 `activity.py` | Request carries `cancel: "eas:<id>"` (refused), `rank` is a float, `est_*` fields are not contract fields, class names differ from the phone's | EAS |
| PR 39 tool contracts | 2 of 30 conform. 38 arguments lack a description; `pattern`, `minLength`, `default` and arrays are outside the portable v1 subset (laptop-only until a v1.1 adds them to both runtimes); `recall` has no area; 4 `changes_others` tools use `never` (valid only because they need granted capabilities; moderation removals should be `always`) | tool runtime |
| ekibph `memstore.py` | Items have `refs` and versions but no `method` (explicit/inferred/imported), `confidence`, `extractor`, `app` or `device` | Memory Steward |
| PR 34 `memory.json` | Explicit "remember that" facts and extracted facts are stored alike | multimodal |
| ixOS entity-core | Conforms (tests/contracts.rs). The phone has no `discord_*` or dotted capabilities, so those tools don't convert, by design | iPhone entity |
| everywhere | No server serves a capability profile yet | integration |
