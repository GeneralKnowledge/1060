# Workbench: a recursive problem solver for small models (stage 1)

> Any request that is too difficult to solve directly must be transformed into smaller requests until the system can
> solve and verify the individual parts. (Design principle, 2026-12-15)

The Workbench is a layer above the engine, not a new agent framework. Bonsai stays the model; `serve.py --agents N`
stays the way several conversations share one copy of the weights. What this adds is the **task tree as the source of
truth**: every decomposition, attempt, verification, diagnosis and result is an event in a persistent, hash-chained
journal, and the tree the dashboard will show is that state, not an animation drawn afterwards.

Stage 1 (this folder) is the journal, the rules, a model-agnostic solver loop, and a scripted run. No model and no
GPU are involved yet; nothing here changes the engine, serve.py or any default.

## The loop

```
request ─► definition of done ─► attempt (or decompose first) ─► evaluate against the definition of done
                                                                   ├─ pass: keep it, unblock what waits on it
                                                                   └─ fail: diagnose, then change the problem
children all done ─► integrate attempt on the parent ─► evaluate against the PARENT's definition of done
root verified ─► run done (anything that could not be done is reported, not hidden)
```

| Diagnosis | What must happen next (enforced) |
|---|---|
| `too_large` | decompose into smaller tasks; the next attempt integrates them |
| `missing_knowledge` | decompose with a research child; then attempt again with what it found |
| `missing_information` | ask the person (the task pauses until an answer), or a child inspects the project |
| `implementation_difficulty` | decompose to isolate the failing operation |
| `failed_verification` | an integration failed: reopen the specific failing child, the parent waits for it |
| `wrong_approach` | same task, an approach different from every one that already failed (my addition) |
| `boundary` (`information`, `physical`, `permission`, `capability`, `impossible`) | the task ends with the reason; whoever waits on it must replace the piece or fail in turn |

## Rules the journal enforces

They live in the reducer (`journal.apply_event`), so a replayed journal obeys them too, and a brain that breaks one
gets `IllegalTransition` and nothing is written.

1. **Definition of done.** A task needs acceptance (criteria, checks, required level) before its first attempt.
2. **Failure changes the shape.** After a failed attempt: a diagnosis, then a decomposition, a reopened child, an
   answered question, or a new approach. An identical retry is refused (approaches compared after normalising).
   Only infrastructure failures (agent or engine crash) may be retried as-is.
3. **Solved branches stop.** Done tasks take no new children or attempts; only their parent's failed integration
   can reopen them.
4. **Parents verify children.** A decomposed task waits on its children and finishes only through an `integrate`
   attempt evaluated against its own criteria. The run is done only when the root task is.
5. **Remember what failed.** Every attempt keeps its approach, evaluation checks, diagnosis and failed approaches;
   `context_for(task)` hands a worker exactly that plus its lineage, dependencies' results and a person's answers.

**Verification levels.** `verified` = every objective check in the definition of done was run *by the runtime*
(`checks.py`) and passed: `assert` checks on workspace files, and `test` / `command` checks run on a copy of the
workspace inside the coding-agent bubblewrap sandbox. The reducer accepts `verified` only from an evaluation written
by the runtime with trusted-runner evidence for each of those checks, so a model (or a script) can never make its own
work verified by returning a successful JSON reply; anything a brain attaches as "evidence" is dropped. If the
sandbox is missing, the check is recorded as not run and the task fails as "cannot verify" (boundary: capability),
with no unsandboxed fallback. `reviewed` = an evaluator judged it against the criteria (review, editorial,
feasibility, source checks for now). `unverified` = accepted without either, only where the acceptance allows it. A
pass below the level a task asks for counts as a failure. Every result keeps its level.

**Limits per run** (all journaled as `limit_reached` when hit): tree depth, tasks, children per task, agents, attempts
per task, tokens per run and per task, runtime. Defaults in `journal.DEFAULT_LIMITS`. Budgets are hard: once the run's
token or runtime budget (or a task's token budget) is used up, no new attempt can start (refused in the reducer, so
also on replay), the solver stops scheduling, lets the steps in flight end and finishes the run as failed with the
reason. `budget(run, task)` tells a brain how much is left, so stage 2 can cap each request's `max_tokens`.

**Recovery.** A crash in a worker step (brain, engine, this code) is an infrastructure failure: the open attempt is
marked aborted (no diagnosis, not counted as a failed approach or in the scale statistics), the task is requeued, and
the agent is released exactly once. A running task that stalls with no worker attached is recovered the same way.
After `max_attempts` crashes the task gives up and whoever waits on it is told, so the run ends honestly, never stuck.

**Accumulated capability.** `library(query)` returns verified or reviewed solutions from every run: what was asked,
how it was split, what failed, what worked and how it was checked. `context_for(task)` now hands each worker the
closest earlier solutions from other runs (`prior_solutions`) and `working_scale()`: per role, the largest task size
whose first-try attempts pass at least 70% (over at least 3 attempts). `scale_stats()` has the raw pass rates. The
decomposer does not act on them yet: that needs the model (stage 2).

## Components and where they are

| Role | Stage 1 | Next |
|---|---|---|
| Decomposer, Worker, Evaluator, Diagnoser, Integrator | Brain interface in `solver.py`; `ScriptedBrain` in `sim.py` | stage 2: one Bonsai model, different prompts and JSON schemas per role |
| Scheduler | `Solver.solve`: ready tasks onto idle agents, threads | requests carry `request_metadata(task)` (activity/1.0) to `serve.py --agent-policy`; conversation id = task id |
| Coordinator | `Solver`: failed dependencies, questions, stalls, finishing the run | stage 5: review and final report assembly |
| Shared workspace | `write_artifact` (path-checked, versioned, hashed), findings with refs | stage 3: reuse findings across tasks, duplicate detection |
| Tools | `record_tool_call` links to the tool runtime's `call_id`/`audit_id` | `experiments/tooluse/runtime.py` permissions and approvals; code runs only in `experiments/agent/sandbox.py` |
| Observability | `wb.py` (tree, task, events, verify), `api.py` (JSON + server-sent events, 127.0.0.1, read-only) | stage 4: dashboard; stage 6: iPhone, Discord |

Tasks are activities in the shared contracts: `act_` ids, the activity/1.0 states, `to_activity()` and
`request_metadata()` validate against `experiments/contracts/schemas/activity.schema.json`. The event envelope is
`schemas/workbench.schema.json` (`workbench/0.1`, a local draft, not yet one of the shared contracts).

## Events

`run_created`, `task_created` / `subtask_requested` (+ `task_accepted` / `task_rejected`), `acceptance_set`,
`agent_registered` / `agent_assigned` / `agent_released`, `task_started`, `attempt_started`, `progress`,
`finding_published`, `artifact_created`, `model_call`, `tool_call`, `attempt_finished`, `evaluation`, `diagnosis`,
`decomposed`, `question_asked` / `question_answered`, `task_reopened` / `task_requeued`, `dependency_blocked` /
`dependency_resolved` / `dependency_failed` / `dependency_dropped`, `task_paused` / `task_resumed`, `task_completed`,
`task_failed`, `task_retried`, `task_cancelled`, `stall_detected`, `limit_reached`, `intervention`, `run_finished`.

Each event: `schema, run_id, seq, at_ms, type, actor {kind, id}, task_id?, data, prev_hash, hash`. One SQLite file
(WAL) holds the journal and the current state, written in one transaction per change (`BEGIN IMMEDIATE`, so
threads and processes can share it). `verify(run)` checks the chain; `replay(run)` rebuilds the state from the
journal alone and the tests require it to equal the live tables.

## Running

```bash
cd experiments/workbench
python3 -m unittest discover -s tests            # 37 tests, ~2.5 s, CPU only
python3 sim.py --root /tmp/wb --delay 0.3        # the scripted image-generation run (a demo, not a measurement)
python3 wb.py --root /tmp/wb show                # the tree; also: task <id>, events --follow, verify, library, stats
python3 wb.py --root /tmp/wb serve --port 8091   # read-only JSON API; on the laptop tunnel it like the mind dashboard
```

The scripted run splits "Build a working image-generation feature" into 16 tasks over 5 levels and uses every
diagnosis. Its "verified" results come from real runtime asserts on the files the script wrote (the first e2e test
file really fails its assert), not from the script saying so; that proves the plumbing, not the quality of any
work. The backend's first integration fails verification and sends the request handler back, the e2e test
replaces a mocked approach, the interface asks which UI, model choice gets a research child, and publishing hits a
permission boundary and is dropped and reported instead of subdivided.

## Not done yet (next stages)

- Stage 2: the Bonsai brain. Role prompts with JSON-schema replies through `serve.py` agents (one weight copy), the
  coding-agent sandbox for every check that runs code, tool calls through the governed tool runtime. A first CPU run
  with a small stand-in model, then one laptop run through the coordinator.
- Stage 3 onwards: shared findings reuse, the live tree dashboard (reusing `mind/dashboard.py`'s approach), final
  report assembly, iPhone and Discord views over the same events.
- Open: the decomposer acting on `working_scale()` (choose task sizes per role), a runner for source checks, and
  whether `workbench/0.1` should become a shared contract once a second consumer (dashboard, phone) reads it.
