# 64K shared context, 16 independent agents

Milestone set 2026-12-07 (thread "Keep the GPU busy with mixed 64K agents"): many agents reasoning over one
shared 64K context instead of each holding its own, plus a scheduler that keeps the GPU busy without hurting
interactive agents. No matmul kernel changes in this milestone.

## Three kinds of memory

| | What | Where it lives in the engine | Cost |
|---|---|---|---|
| Shared context | immutable prompt: repository, documents, evidence, instructions | a prefix snapshot (`ASEQ ... K n`): its paged K/V blocks are shared by reference (refcount, never copied, never written), plus one copy of the recurrent state at position n | 32 KiB per token once (64K = 2 GiB) + ~50 MB per snapshot |
| Private agent state | each agent's own question, answer and DeltaNet/conv state | the agent's own blocks after the shared ones; its State and recurrent state | ~50 MB recurrent state per agent (= the K/V of ~1,600 tokens) + 32 KiB per private token |
| Shared working memory | findings, code changes, tool results, decisions | not in the engine: the harness / 27B planner (see below) | only the tokens an agent is actually given |

Why this works on a hybrid model: the recurrent (DeltaNet) state cannot be shared by reference, because every
token rewrites it, but it is a fixed ~50 MB, so each agent copies it once when it starts (`OK a n ms prefix`,
the ms is that copy). The K/V, which grows with length, is shared.

Memory, 9B, fp16 K/V (32 KiB per token):

* 16 private 64K contexts: 16 x 2 GiB = 32 GiB. Impossible (about 2.3 GiB of pool on a 6 GB card).
* One shared 64K context + 16 agents with 1K private tokens each: 2 GiB + 16 x 32 MiB of K/V + 16 x 50 MB
  of state. The state, not the K/V, is now the per-agent cost.

## Context generations

A new generation is the previous one plus new evidence, saved as another snapshot (`ASEQ` of the old
generation's tokens + the new ones, `K` at the end). Only the new tokens are prefilled (the old generation is
the reuse point), and the new snapshot shares every old block, so a generation costs its new tokens' K/V + one
state copy. Agents keep the generation they started on (their blocks stay referenced); new agents start from
the newest. `PPIN n` pins a generation so pool pressure never evicts it; unpinned ones are evicted oldest first.

## What is expected to limit it

Decode attention reads each agent's whole context every token. At 64K that is 2 GiB per agent per token,
against 2.6 GB of weights read once per pass for everyone. So 16 agents at 64K depth should read ~35 GB per
pass (roughly 0.2-0.25 s at the measured 150-175 GB/s): around 60-80 tok/s in total, not the 221 tok/s of
16 agents at short context. The bench measures it (`dec_gbs`, `kv_gb_read`, `dec_pass_ms`). If it is
confirmed, the next step is a shared-prefix attention pass: read each shared block once per pass for every
agent on that generation, then merge with each agent's private part (an attention kernel, not a matmul one).
That is the measured reason the user asked for before any kernel work.

## Scheduler (built, opt-in: `BONSAI_AGENT_SCHED=1` / `ASCHED P 1`)

* Inter-token target (`BONSAI_AGENT_ITL_MS`, 250): while agents generate, prefill passes between two decode
  passes fill the target minus the measured decode-pass time, 16 to 128 tokens per iteration
  (`BONSAI_AGENT_CHUNK_MIN/MAX`). With nobody generating, 128 tokens back to back.
* Two prefill classes: short prompts (`BONSAI_AGENT_SHORT_TOK`, 2048 left) fewest-left first, long ones oldest
  first, and long prompts keep at least `BONSAI_AGENT_LONG_PCT` (50) % of the prefill passes when both wait.
  Short-first alone (SRF) starved long prompts (hog TTFT up to 332 s); this bounds the slowdown to 2x.
* Admission bypass (`BONSAI_AGENT_ADMIT_AGE_MS`, 0 = strict oldest-first as before): a waiting request that
  fits in the free blocks may start ahead of an older one that does not, until the older one has waited that
  long; then the freed blocks collect for it.
* Counters (`ASCHED`): GPU busy time, idle time while work was ready, longest host gap, decode passes and
  tokens, prefill passes by class, K/V bytes read, block use (in use / shared / held by snapshots), bypasses.

Everything is scheduling only: ids are the same as the old scheduler at the same kernel widths.

Also fixed: with paged K/V, an agent that follows another's in-flight shared prefix (`FOLLOW`) used to
reserve a private copy of the whole prompt before following, so a 64K shared context could never be
followed. It now reserves only after it has taken the shared blocks.

## Bench: `shared_ctx_bench.py` (run_night part `sharedctx`, about 25-35 min)

One engine (paged, no checkpoints, 4 prefix slots, `FUSE=0`; 16 agents, falling back to 12 or 8 if the pool
cannot hold one full context next to them). The shared context is this directory's sources (repository
analysis); each agent gets its own role question (logic, coding, research, verification, planning, tools).

1. fill: generation 0 prefilled once (the one-off TTFT), decode at 64K depth.
2. 4 / 8 / 16 agents on it at once: aggregate and per-agent tok/s, TTFT, blocks in use vs private contexts,
   GPU busy/idle, bytes read; agents 0-3 exact vs alone (kernels forced to one width).
3. different task lengths (answers 32-512, private prompts up to 1.5K) for 75 s, old vs work-conserving
   scheduler: TTFT p50/p95/max, fairness (Jain), waits, pool occupancy.
4. generations: 8 agents decode on generation 0 while generation 1 and 2 are built (+1K each); new agents start
   on them. Update time, blocks per generation, decode rate and longest pause during the update, old vs new
   scheduler (this is also the mixed prefill/decode test).

## Shared working memory (proposal, not built)

An agent should not read other agents' conversations. Proposed:

* A findings log owned by the orchestrator (with the 27B planner as its editor): short typed items
  (FINDING, CODE_CHANGE, TOOL_RESULT, DECISION), each with a source agent, generation and confidence.
* A running agent gets only the items routed to it, appended to its own history as one message (it pays
  for those tokens only, its K/V and state stay valid: the engine's live continuation).
* Verified items are folded into the next context generation in batches (one prefill of the batch), so
  new agents start with them already in the shared context.
* The 27B planner's events (TASK, HYPOTHESIS, VERIFY ...) become agent tasks against a named generation;
  agents' RESULT / EVIDENCE / TOOL_REQUEST go back to it. Interface agreed with the planner thread
  (`experiments/planner/PROTOCOL.md` on its branch).
