# 27B planner / 9B workers: event protocol (draft v0)

Thread "Build a 27B planner with 9B worker agents". Step 1 (feasibility, `run_feas.sh`) measures whether the parts
can coexist; this file is the proposed design for steps 2-5. Nothing below is built yet.

## Shape

```
 llama-server (CPU)                 orchestrator (Python, CPU, ~0 load)               serve.py --agents N (GPU)
 Bonsai-27B PTQ1_0   --SSE tokens-->  line parser -> event log (JSONL, one file)  --HTTP-->  Bonsai-9B agents
 planner, 1 slot     <--new turn----  scheduler, file locks, tool runner          <--SSE---  coder/tool/verifier
```

- Two independent engines, unchanged, joined only by HTTP. llama.cpp keeps its CPU kernels, mmap and slots; our
  GPU engine keeps agent mode (shared prefix, paged/contiguous KV, fused join, admission).
- The orchestrator is code, not a model. The "orchestrator" role the 27B can address is this code's scheduler.

## Events

Every event is one JSON object on one line. The 27B writes them under a llama.cpp GBNF grammar (`feas_probe.py`
`GBNF`), so every line parses; workers write them as JSON via our engine's `json_schema` mode. Common fields:
`ev`, `id` (short, unique per writer), `after` (ids it depends on), `to` (role), `text`.
Dispatch fields (agreed with the GPU scheduling thread, branch qoga3z `SHARED_CONTEXT.md`): `gen` = shared-context
generation id the task runs on (default: newest), `prio` = `interactive` | `background` (default interactive for
TASK/VERIFY, background for HYPOTHESIS probes). Task `text` stays under ~1.5K tokens; each dispatched event becomes
one agent request = generation tokens + task.

| ev | written by | meaning | orchestrator action |
|---|---|---|---|
| PLAN | 27B | goal or sub-goal | log; no action |
| HYPOTHESIS | 27B | explanation to test | may spawn a read-only TASK to the tool agent |
| TASK | 27B | one concrete action for a role | dispatch as soon as `after` ids are COMPLETE/EVIDENCE |
| TOOL_REQUEST | 27B or 9B | proposed operation | read-only: run at once; writes/irreversible: gated (below) |
| REVISE | 27B | replaces or cancels earlier ids (`replaces`) | cancel running tasks it replaces (ASTOP), dispatch new |
| VERIFY | 27B | independent check | dispatch to verifier agent, which did not do the work |
| EVIDENCE | 9B | finding, with `for` = task id, `kind` = fact/error/question | append to log; feed to 27B (below) |
| RESULT | orchestrator | tool output (truncated, with byte count) | append to log; feed to the asking agent |
| COMPLETE | 27B | task or whole goal done | close ids; whole goal: stop workers, final review |

## Feedback while the 27B is still writing

The 27B cannot read new input in the middle of one generation, so feedback arrives at **turn boundaries**:

1. The 27B's turn ends after a short burst (max ~120 tokens, or at a `CHECKPOINT` stop line in the grammar).
2. The orchestrator appends any new EVIDENCE/RESULT lines since the last turn as the next user message and starts
   the next turn at once. llama.cpp's prompt cache keeps the prefix, so only the new lines are prefilled
   (CPU prefill of ~100 new tokens is a few seconds; step 1 measures it).
3. If nothing new arrived, the 27B simply continues.

So the 27B never waits for workers and workers never wait for the whole plan: they start on the first TASK line
(step 1 measures time to first TASK) and the 27B sees their evidence one burst later.

## Safety: speculative vs consequential work

- Read-only work (read files, grep, run tests in a scratch copy) runs concurrently with no coordination.
- Each agent edits in its own git worktree. Merging into the shared tree is a TOOL_REQUEST the orchestrator applies
  one at a time, after a VERIFY on that diff passes. Two edits to the same file are serialised.
- Irreversible operations (pushes, deletes outside the worktree, network writes) are never run by the orchestrator;
  they surface to the person.

## State

Shared context (GPU side, qoga3z): the repo excerpts, goal and verified findings live in one pinned shared prefix
(up to 64K tokens, K/V shared by reference across up to 16 agents). New verified findings are folded into the next
*generation* in batches; running agents keep the generation they started on. Unverified evidence routed to one
running agent is appended to that agent's own history as one message. Agents never read each other's
conversations; the orchestrator owns the findings log and decides what becomes shared.

- One append-only `events.jsonl` per run is the shared task history and the replay/debug record.
- Each 9B agent gets only what it needs: the task, its `after` evidence, and file excerpts, not the whole log
  (keeps per-agent context small: 4-8 agents x 4-8K fits the GPU).
- The 27B context holds the goal, its own events, and summarised evidence; the orchestrator trims old RESULT bodies
  to keep it under the CPU-affordable context (prefill cost on the CPU is the limit, measured in step 1).

## Failure handling (step 5)

- Agent timeout or crash: EVIDENCE `kind=error` to the 27B; task retried once on another agent.
- Malformed worker output: one retry with the schema error; then EVIDENCE `kind=error`.
- 27B too slow or OOM: the orchestrator can fall back to the 9B as planner (worse plans, still runs).

## Evaluation (step 6)

Same tasks, three systems: 9B alone (existing agent harness, `experiments/agent`, branch lpy3cs: 0/2 on the
codebase tasks tonight), 27B alone (CPU, slow), 27B planner + 9B workers. Score hidden-test pass rate, wall time,
and tokens per engine.
