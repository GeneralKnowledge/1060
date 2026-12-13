# Self-organising multi-agent scheduler: mapping of serving schedulers onto our agent engine

Thread "Build a self-organising multi-agent scheduler", 2026-12-12. Branch `claude/project-thread-qzjcry`
(integration gkdu7e + qoga3z). Step 1 (telemetry, `ATEL`) and step 2 (`agent_scheduler_bench.py`) are built. This
note is the reading the user asked for before step 3: what mature schedulers do, what we already have, and what is
actually missing. Sources were read from their current main branches (2026-12-12). Nothing here is measured yet;
the laptop run of `run_sched.sh` will provide the first numbers.

## 1. What each system does (the parts that matter to us)

| System | Mechanism (file) | In one line |
|---|---|---|
| Sarathi-Serve | `sarathi/core/scheduler/sarathi_scheduler.py` | Per iteration a **token budget** (`chunk_size`): running decodes first (1 token each), then chunks of running prefills, then new requests, until the budget is used. Optional **dynamic chunk schedule**: the chunk shrinks as a prompt gets deeper (attention cost grows). Memory is allocated when a request is admitted. |
| TensorRT-LLM | `batch_manager/capacityScheduler.cpp`, `microBatchScheduler.cpp` | Two separate decisions. **Capacity**: who may run at all (GUARANTEED_NO_EVICT reserves blocks to completion; MAX_UTILIZATION admits more and pauses on pressure; "beneficial to skip" defers a request whose prefix blocks another scheduled request is about to produce). **Micro-batch**: which tokens go in this step under a token budget; context chunking policies EQUAL_PROGRESS (all prompts advance together) or FCFS (oldest takes the budget); reused prefix tokens do not count against the budget. |
| SGLang | `managers/schedule_policies/` (`policy.py`, `planner.py`, `rankers/hrrn.py`, `bounded_lpm.py`) | Waiting-queue ranking policies: LPM (longest prefix match), DFS-weight (radix-tree order), **HRRN (highest response ratio next, token-based aging)**, shortest-prefill-first, UniBoost (tail-aware boosting), FCFS, LOF. In-batch prefix dedup: a waiting request sharing a prefix with one being admitted is deprioritised so it reuses the cache. Bounded LPM limits overtaking on long queues. |
| llama.cpp server | `tools/server/server-context.cpp` (`update_slots`, `create_checkpoint`) | Fixed slots; a request takes the slot whose cached prompt it shares most (`slot_prompt_similarity`). Each step one shared batch: every generating slot's token, then prompt tokens up to `n_batch`. Recurrent / hybrid models keep **context checkpoints** of the state with a minimum spacing, so a changed history restarts from the nearest one. |
| vLLM (v1) | `vllm/v1/core/sched/scheduler.py` | Per-step `token_budget` over running then waiting requests; `long_prefill_token_threshold` caps one request's chunk, adaptively `max(threshold, budget / n_requests)`; priority scheduling with **preemption** of the lowest-priority running request when blocks run out (its KV is recomputed later). |
| baby-vllm | (educational) | Same ideas as vLLM in a few hundred lines; useful to read, nothing new to borrow. |

## 2. Mechanism map: what we already have and what is missing

| Mechanism | Source | Ours today | Gap |
|---|---|---|---|
| Decode + prefill in one step under a token budget | Sarathi, vLLM, llama.cpp | **Fused passes** (`BONSAI_AGENT_FUSE`, default): one 16-column GEMM pass = w decode columns + 16 - w prompt columns of ONE joiner. Other joiners get separate prefill passes worth `CHUNK_MS` (150 ms). | Budget is "16 columns, one joiner" + a time budget for separate passes; no token budget shared across several joiners in a pass. Fused only when 1 <= w <= 14. Separate prefill passes stall every decoder (`stall_ms` in ATEL measures this). |
| Chunk size that adapts to prompt depth / load | Sarathi dynamic schedule, vLLM adaptive threshold | `BONSAI_AGENT_SCHED=1` (qoga3z): 16-128 prompt tokens per iteration to fill an ITL target (250 ms). Fixed 16-position prefill windows. | No cost model of prefill-pass time vs depth; ITL target is a constant. |
| Capacity vs micro-batch separation | TensorRT-LLM | Paged mode: `ma_admit` reserves prompt + max_new blocks (= GUARANTEED_NO_EVICT), oldest first, `ADMIT_AGE_MS` bypass. Default (contiguous) mode: capacity = number of agent slots, fixed at start. | No capacity decision in default mode beyond "a slot is free". No MAX_UTILIZATION-style "admit more, pause later". |
| Defer a request whose prefix is being computed | TensorRT-LLM beneficial-to-skip, SGLang in-batch dedup | **FOLLOW** (default): an agent whose prompt starts with a prefix another agent is computing and will save waits for it (state 5). Prefix cache (`BONSAI_PREFIX_SLOTS`), pinned generations (`PPIN`). | Covers the important case. No radix tree: hybrid DeltaNet state exists only at saved points, so prefix reuse is snapshot-based by design (same constraint as llama.cpp checkpoints / FlashStates). |
| Prefix-aware queue order | SGLang LPM / DFS-weight | Request manager (serve.py, the bench) is FIFO; slot choice by longest common prefix (as llama.cpp). | Queue order never considers shared prefixes. Only worth it if co-scheduling sharers is cheaper (see 3C). |
| Aging / fairness | SGLang HRRN, UniBoost; vLLM priority | FIFO (default), SRF (`BONSAI_AGENT_SRF`, starves long prompts), SCHED=1 two classes with `LONG_PCT` share. | **No aging.** HRRN is the direct fix for the FIFO-vs-SRF trade-off. |
| Preemption | vLLM (recompute), TRT MAX_UTILIZATION (pause) | None: a started request runs to the end. | See 3B: for us a pause is nearly free. |
| Recurrent-state checkpoints | llama.cpp context checkpoints | Turn-boundary checkpoint `ASEQ ... C c` (1 per agent, `BONSAI_AGENT_CKPT`), live continuation, prefix snapshots. | One checkpoint per agent (llama.cpp keeps several with spacing). Fine for chat turns. |
| Execution width choice | (none of them: GPU servers batch all running requests up to `max_num_seqs`) | Static crossover: mat-vec up to `GEMM_MIN`-1 (4), GEMM beyond; every ready agent joins every pass. | No cost-based choice (3A). |

**What is genuinely missing** (everything else exists in some form): (1) aging, (2) a shared per-pass token budget
for several joiners, (3) cheap preemption / pausing, (4) a concurrency decision in default mode, (5) a measured
cost model the scheduler can consult. Prefix-aware ordering is optional and depends on 3C.

## 3. The user's three hypotheses, mapped onto the engine

### A. Predictive width scheduling, S(w) = useful tokens / predicted pass time
Measured pass costs on the 9B (laptop runs): mat-vec 1-4 columns 17.5 / 20.8 / 26.6 / 35.8 ms, GEMM 8 columns
~45 ms, 16 columns ~72 ms; a separate prefill pass of 16 prompt tokens ~52-60 ms. ATEL's `dec_w` gives the live
table (count and ms per width), so S(w) can be learned online per GPU / model rather than hard-coded.

Where width is actually a choice:
- **Decode passes**: including every ready agent maximises tokens per second almost everywhere (S(3) 113 vs
  S(4) 112 tok/s is the one flat spot). Leaving an agent out only helps the others' latency in the mat-vec range.
  So S(w) matters little for the decode pass itself.
- **Prompt columns per pass**: a fused pass at w = 4 spends 72 ms for 4 decode + 12 prompt tokens, against 35.8 ms
  for 4 decode tokens alone: the 12 prompt tokens cost ~36 ms (3 ms each, cheaper than a separate pass at ~3.5 ms
  each, and without the full stall). The cost model decides how many prompt columns are worth adding per pass.
- **Admission / concurrency**: whether to start prefilling another request now (prefill time now, wider decode
  later). This is the real "how many agents" decision and where S(w) pays off.

### B. Recurrent-state-aware scheduling
Each agent slot holds a DeltaNet + conv state (~50 MB) and its K/V. States, from cheapest to dearest to use:
resident live (continue: prefill only the new tokens), turn checkpoint, prefix snapshot (copy ~50 MB + shared or
copied K/V), none (full prefill). Consequences:
- **Pausing is nearly free.** A running agent that is simply left out of the next passes keeps its state and K/V in
  place; resuming costs nothing. vLLM's preemption recomputes or swaps K/V; ours does not have to. This makes
  priority (an urgent short request overtaking long generations) cheap, as long as a free slot exists. With more
  slots than the target width, slots act as a parking area.
- **Eviction should be by rebuild cost**, not LRU: an idle slot's cached conversation costs (its length x prefill
  cost) to rebuild; the cheapest to lose should go first.
- **Routing** by state residency already happens (longest common prefix slot choice); the scheduler could also
  delay a continuation briefly when its slot is busy rather than rebuild elsewhere.
- Admission must count state memory (50 MB per slot) separately from K/V: the paged pool already does this split.

### C. Work-conserving agent groups
The engine is already work-conserving at decode (no pass waits for a fuller batch) and FOLLOW groups prefix sharers
at prefill. Grouping prefix sharers in the same DECODE pass only pays when attention over the shared blocks is read
once for the group: that is the shared-tile attention kernel in the paper thread (`BONSAI_AGENT_SHATT`, branch
ic3som). Without it, prefix-aware decode grouping changes nothing measurable. So 3C should be tested after SHATT has
laptop numbers, and coordinated with that thread.

## 4. Proposed step 3 (after the laptop data), all opt-in and scheduling-only

1. **HRRN joiner order** (`BONSAI_AGENT_POLICY=hrrn`): pick the next prompt to prefill by
   ratio = 1 + waited / predicted prefill time, waited measured in prompt tokens processed since arrival (SGLang's
   token-based aging, independent of GPU speed). Short prompts go first, any waiting prompt's ratio grows without
   bound, so nothing starves. Replaces the FIFO / SRF / LONG_PCT trio with one rule.
2. **Shared per-pass prompt budget**: a fused pass carries prompt columns from more than one joiner (in HRRN order)
   when the first joiner's window ends inside the pass; budget from the cost table.
3. **Priority by pausing**: an interactive request can pause background decoders while it prefills and for its
   first tokens, within a bound on the background ITL.
4. Step 4 (**adaptive concurrency**): a soft target width from S(w) and the queue: admit the next request when the
   predicted aggregate gain outweighs the predicted ITL cost to running requests, never waiting to fill a batch.

Exactness: these change only which agents and positions run in which pass, never what a pass computes. With the
default kernel policy, ids can still split at near-ties when an agent's decode width moves between mat-vec and GEMM
(already accepted for joins); with `AGEMM 1 9` ids do not depend on scheduling at all. Each policy gets the bench's
id comparison under `AGEMM 1 9`.

## 5. What the laptop run (run_sched.sh) should tell us first
- `empty%`: whether the GPU is ever idle with work waiting (host gaps) or only when there is no work.
- `stall%` and `pf%` vs `dec%`: how much decode time prefill steals; mixed workloads are expected to be
  prefill-dominated (a 16-token prefill pass costs more than an 8-wide decode pass).
- `narr%` and the width histogram: how often decode runs narrower than the live requests (agents stuck in prefill).
- Per class (S4, S5): short-request TTFT behind long prompts under FIFO (default) vs work-conserving, i.e. how much
  aging can win.
- Slowdown vs alone and Jain's index per scenario: the per-request side the aggregate numbers hide.
