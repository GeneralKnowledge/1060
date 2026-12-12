# Memory Steward: autonomous memory paging for agent context

Thread "Design a Memory Steward for agent context", 2026-12-12. User's proposal (Memory Steward, typed memory,
60/75/85/90 % thresholds, hierarchical memory) and follow-up ("Autonomous Memory Paging": keep the original history,
retrieve from it, observer / steward / retriever, typed memories). This document is written against the code as it is
on the integration branch `gkdu7e` (65ca3d4), the shared-context branch `qoga3z` (carried by `ic3som`), the planner
branch `77y8j1` and the agent harness (`sxywhn`), so the Steward reuses what exists instead of duplicating it.

Phase 1 (this directory) is a standalone prototype: no engine or `serve.py` change, stdlib only.

## 1. What already exists

| Piece | Where | What it does with context today |
|---|---|---|
| Context limit | `serve.py` `generate` / `generate_agent` (lines 978, 1066) | A prompt with `len + 8 > ctx` is refused (HTTP 400). `max_tokens` is clipped to what is left. Nothing shortens a prompt: the client owns the history. |
| Single-conversation reuse | `serve.py` `generate` + `bonsai_serve.c` | Live cache (the last conversation, rolled back to prompt + output), plus state checkpoints at the 2nd `<\|im_start\|>` (end of the system prompt) and the last one (assistant header). |
| Agent reuse | `serve.py` `AgentEngine.acquire` (823), `multi_agent.h` `ASEQ ... K k C c` | A request takes the free agent whose last conversation it continues furthest (longest common prefix, else least recently used). Reuse sources: `live`, `ckpt` (turn-boundary state checkpoint, ~50 MB), `prefix` (shared system-prompt snapshot, `K` at the 2nd `<\|im_start\|>`), `none`. |
| Per-agent memory | `multi_agent.h` | DeltaNet/conv state ~50 MB + checkpoint ~50 MB per 9B agent; fp16 K/V 32 KiB per token. Paged mode reserves prompt + max_new at `AGEN`, reclaims idle agents' cached conversations (LRU), then prefix entries. |
| Context generations | `qoga3z` `SHARED_CONTEXT.md` (not merged into `gkdu7e`; `ic3som` carries it) | One shared, immutable prefix; a new generation = old one + new tokens, saved as another snapshot; `PPIN` pins a generation; agents keep the generation they started on. "Shared working memory" (a findings log folded into the next generation) is a proposal, not built. |
| Planner protocol | `77y8j1` `experiments/planner/PROTOCOL.md` | Events carry `gen` and `prio interactive\|background`; verified findings are folded into the next generation; the orchestrator trims old RESULT bodies. Planner is paused. |
| Client-side compaction | `sxywhn` `experiments/agent/agent_bench.py` `compact()` + `Budget` | The only context-limit handler that exists: shortens old tool results, then drops the oldest steps with a note ("read the files again"). It is *sticky* (fixed between compactions, so the server keeps its cached prefix). This is the `truncate` baseline below. |
| Summary evidence | `summ-split-vs-single` runs (`ufuwog`) | Split map/reduce summaries copied two map errors into the final answer: generated summaries propagate errors, so a summary must be checked against its sources. |

What follows from this:

* The engine knows tokens and recurrent state, not conversations. Nothing in it needs to change for a Memory
  Steward to work. The Steward belongs in the client layer, between a harness (agent_bench, the orchestrator,
  any OpenAI client) and `serve.py`.
* **Rebuilding the state is already how the engine works.** A rebased prompt is the same system prompt followed by
  new tokens (memory + verbatim tail). The engine finds the `prefix` snapshot at the end of the system prompt and
  prefills the rest; the DeltaNet state is rebuilt from text. It is a new state, not the old state compressed. The
  memory is a lossy text view; the archive is the lossless part.
* **The switch can only happen at a turn boundary**, because the client sends a whole prompt per request. A running
  generation is never touched. That is the "never mutate live context" rule, enforced by construction.
* **Prefix stability matters more than size.** The engine reuses the longest unchanged prefix. Between two rebases the
  prompt must only grow at the end (as `Budget` already does). Anything that changes per turn (recalled excerpts) is
  attached to the newest turn and then kept there.

## 2. Architecture

```
 harness / client ──turns──▶ Session ──prompt──▶ serve.py (unchanged) ──▶ bonsai_serve / agents
                               │  ▲
            observer: Policy   │  │  memory version v + verbatim tail (switch only between requests)
                               ▼  │
   archive (SQLite, lossless) ◀── Steward (background job: digest, validate, publish v+1 or nothing)
     messages + FTS5                │
     typed items + refs             └── extractor: rules (CPU, free) and/or the model via serve.py
     segment summaries (levels)         ("priority": "background", scheduler thread)
     versions                       retriever: per-turn recall of items + original messages
```

* **Observer** (`Policy`): prompt tokens / usable context, where usable = engine context - reserved generation -
  margin. States and actions (user's starting thresholds, not measured optima):

  | Fill | State | Action |
  |---|---|---|
  | < 60 % | normal | nothing |
  | 60 % | prepare | measure what is pending; no version yet |
  | 75 % | compress | the steward digests whole segments (~900 tokens) of older turns in the background |
  | 85 % | rebase_prepare | digest everything up to the fresh tail; (Phase 3) shadow-prefill the replacement prompt |
  | 90 % | protect | at the next turn boundary, switch to the newest validated version + verbatim tail |

  If the steward is behind at 90 %, it runs inline (counted as `sync_steward`: the cost opportunistic work avoids).
  A rebased prompt targets 45 % of usable, so it can grow again before the next switch (hysteresis).
* **Steward** (`Steward.step`): reads messages after the watermark up to the fresh tail (never the tail), segment
  by segment; extracts typed items with source refs and a segment summary; validates; publishes version v+1 in one
  SQLite transaction. On any error nothing changes and the failure is recorded (recovery = keep the last good
  version). Level-0 summaries are folded into level-1 when there are too many (LCM-style summary tree).
* **Retriever** (`ContextBuilder.recall`): for each new user turn after a rebase, FTS5/BM25 search over items
  (including superseded and episodic ones) and the original messages that are no longer verbatim in context; short
  excerpts with `[mN]` refs are pinned to that turn (so the prefix stays stable). Trivial turns ("carry on") skip it.

## 3. What is remembered (knowledge triage)

| Type | Policy | Rendered | Example |
|---|---|---|---|
| constraint | keep verbatim, never dropped (overflow is reported, not hidden) | always | default paths stay identical |
| decision | keep, newer reverses older (old one -> archive, marked superseded) | always | 8-bit KV is the default instead of fp16 |
| result | exact: every number must appear in the cited source; conditions mandatory | by priority | kernel 37 %, end-to-end 4.1 % (9B, 4 agents) |
| open_question | keep until an answer resolves it | by priority | does adaptive width help mixed latency? |
| reference | keep | by priority | PR 57, branch, commit |
| fact / progress / preference | merge: same measurement or subject, newer wins | if room | GTX 1060, 6 GB |
| episodic | drop to segment summary + archive | never (recall only) | the line-404 crash in a debug build |

Validation (the "nothing important was lost" check): items without valid refs are rejected; items whose numbers do
not appear in their sources are rejected (no invented numbers); results without conditions get the source sentence
as conditions (a kernel-level gain cannot lose "kernel-level"); constraints, decisions and numbered results are
re-detected in the raw segment by rules and added verbatim if the extractor missed them. This makes a weak extractor
(the 9B) safe for the no-loss types and lets it add value only where it is better than rules (semantics, links,
resolutions).

Levels: L1 working = rendered memory block + verbatim tail; L2 episodic = archive items, summaries and raw messages
(recalled); L3 long-term = items promoted across conversations. L3 is the same mechanism as the shared-context
proposal on `qoga3z`: verified items folded into the next context generation. It is Phase 3 and needs the planner /
scheduler side; not built here. Usefulness: recalled items gain hits and rank higher in later versions.

## 4. Cost of a rebase on the 1060, and how to hide it

A rebase re-prefills memory + tail from the system-prompt snapshot. Measured 9B prefill rates (project notes): ~300
tok/s at 256 tokens, ~180 tok/s at 15K. A rebase to ~4K tokens therefore costs roughly 15-25 s of TTFT on that turn if
done at the switch. Plan to hide it (Phase 3, no engine change needed):

* **Shadow prefill**: at 85 %, the steward sends the replacement prompt with `max_tokens: 1` as a background request.
  In agent mode `AgentEngine.acquire` then routes the real next request to that agent by longest common prefix, so
  the switch turn reuses it as `live`. Needs: the agent stays free and unevicted until then (paged LRU could reclaim
  it); in single-conversation mode it would evict the live conversation, so shadow prefill is agent mode only.
* The ~50 MB state checkpoint at the last assistant header already covers the next normal turn.

## 5. What the Steward needs from the scheduler thread (it owns this)

1. A request field `"priority": "background"` (the planner protocol already names `prio`): such a request gets an
   agent only when no interactive request is waiting, and never counts against interactive admission.
2. Bounded jobs instead of preemption: a steward job is one segment (~1-2K prompt tokens, <= 900 output tokens), so
   the worst-case delay it adds to an interactive arrival is one job. Optional later: `ASTOP` a background job when
   an interactive request arrives (the job is retried; publishing is atomic, so nothing is half-written).
3. Telemetry that separates background tokens and GPU time from interactive ones (for H2).

Until that exists, the prototype runs steward work between turns (after an answer), which is the same policy at the
client level. `LLMExtractor` already sends `"priority": "background"` (today's `serve.py` ignores unknown fields).

## 6. Hypotheses and experiments

| | Hypothesis | Experiment | Metrics |
|---|---|---|---|
| H1 | Retrieval from the lossless archive replaces much destructive compression | `summary` vs `typed` vs `typed+recall` on the same conversation and budget | key-fact recall by type, stale-decision rate, prompt tokens |
| H2 | Background maintenance lowers interactive latency | opportunistic (steward after answers / background slots) vs synchronous (inline at 90 %) | TTFT p50/p95 of user turns, `sync_steward` count, steward GPU time |
| H3 | Typed memory preserves more than uniform summaries, especially over repeated compaction | uniform summary vs knowledge triage, 5+ rebases per conversation | constraint / decision / numeric recall after each rebase |

Plus `full` (oracle) and `truncate` (today's `agent_bench.Budget` behaviour). Measures: retained-fact accuracy,
decision retention, numerical accuracy (number + conditions), retrieval precision, tokens saved, steward overhead,
answer quality after compaction.

## 7. Phase 1 status (cloud, no model)

`eval_memory.py`: a synthetic 120-turn conversation (~15K tokens) in this project's style with 13 questions whose
answers are planted (constraints, a reversed decision, results with kernel-level vs end-to-end conditions, PR /
branch / commit, an open question answered later, a debug detail), at 4K context (usable 3,520), so the
conversation is rebased 6-8 times. Rule extractor, 3 seeds, key-token recall of the prompt each question would get:

| Mode | Recall | Stale decision shown as current | Mean prompt tokens | Rebases | Sync steward runs |
|---|---|---|---|---|---|
| full (does not fit: 15K) | 13/13 | 1 | 15,300 | 0 | 0 |
| truncate (agent_bench today) | 1/13 | 0 | 3,070 | 0 | 0 |
| summary (uniform, extractive) | 1/13 | 0 | 1,670 | 6 | 0 |
| typed | 13/13 | 0 | 1,870-2,020 | 7 | 0-1 |
| typed + recall | 13/13 | 0 | 1,930-2,370 | 8 | 0 |
| typed (+recall), no background (sync) | 13/13 | 0 | 1,530-3,360 | 6-7 | 6-7 (every rebase) |

How to read it: this checks the plumbing (archive, validation, versions, supersede, rebase, recall, prefix stability:
6/6 unit tests), **not** H1-H3. The rule extractor was written alongside the planted sentences, so `typed` scoring
13/13 is close to circular, and the `summary` baseline is extractive (first sentences), which is a weak strawman.
The real comparison needs the model as extractor and as answerer.

## 8. Next steps

1. **Phase 1b (laptop, one bundled run, ~20-30 min, through the coordinator)**: `eval_memory.py --server ...
   --extractor llm` against the 9B server in agent mode; questions answered by the model and graded; plus a
   paraphrased conversation set the rules were not written for, and a real transcript (agent_bench /
   orchestrator `events.jsonl` already on the laptop). Uniform summary baseline = the same model asked for one
   summary per segment (H3 done properly).
2. **Phase 2**: steward as a service process with a job queue, `priority: background` once the scheduler thread
   exposes it, H2 measured with its arrival-pattern bench (`agent_scheduler_bench.py`) plus steward jobs.
3. **Phase 3**: shadow prefill (section 4), L3 promotion into context generations (`qoga3z`), memory-aware admission.

Out of scope until asked: changing `serve.py` defaults, any engine change, training anything.

## 9. Reading notes

* **Letta / MemGPT** (docs.letta.com): core memory blocks in context, edited by the agent through tools; recall
  memory (full message history, searchable); archival memory (vector store); evicted messages get a recursive
  summary; "sleep-time" agents edit memory blocks in the background. Closest ancestor; difference here: the steward
  is a scheduler-level background job with validation, and the archive is the primary source of truth.
* **LCM-style context managers** (hermes-lcm, lossless-claw; I could not read the BonzTM/agent-context-manager page:
  the fetch service hit its rate limit for github.com twice): raw messages in SQLite before compaction; D0 leaf
  summaries folded into higher levels with lineage to the raw messages; grep / expand / describe tools; trigger at a
  fraction of the window (default 0.35); fresh tail of 32 messages protected. The archive and summary tree here
  follow this shape.
* **Hindsight** (arXiv 2512.12818): retain / recall / reflect; four networks (world, experience, opinion,
  observation); recall fuses semantic, BM25, graph and temporal search (RRF + reranker) under a token budget;
  LongMemEval 39 % -> 83.6 % with a 20B backbone vs full context. Takeaway: separate storing from interpreting;
  our retriever is only the BM25 arm so far.
* **The Compaction Cliff** (arXiv 2608.22752): type-blind compaction kept 53 % of safety rules after one round and 10 %
  after five; knowledge triage into constraint / procedural / belief / preference / episodic with TypeCompact (+
  verifier), TypeDecompose, TypeRetrieve (constraints pinned into retrieval results) kept ~0.96 over five rounds.
  The type table and the verifier here follow it; its key-token metric is the cloud metric above.
* **MemOS, TencentDB-Agent-Memory, OpenMem**: not read in this pass (no fetch); taken from the user's notes: one
  system for text / activation / parameter memory (MemOS: relevant to treating KV, DeltaNet state and text memory as
  distinct resources), a Conversation -> Atom -> Scenario -> Persona hierarchy, and original history kept searchable.

Novelty caution (user's): summarisation, hierarchical memory and archival recall are each established. What could be
new is the measured integration: memory maintenance as a background workload on spare capacity of an exact
multi-agent engine on a 6 GB GPU, with state rebuilt at turn boundaries and its cost hidden by shadow prefill.
