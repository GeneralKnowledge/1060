# EAS experiment: chatbot vs batched observer vs persistent entity (simulated Discord community)

`python3 run_sim.py` (stdlib only, a few minutes on one core). **Mean ±95% CI over 10 seeds**, one simulated 8-hour
evening each. Load 1x is a 30-member server (~1.8K human messages per evening); 4x and 8x scale conversations,
arguments and joins (~6.5K and ~12.8K). GPU = timing model of the 9B agent engine on the GTX 1060 (8 slots), not
measurements. Quality = hand-set user model (DESIGN.md section 6), not real people: use it to choose what to test with
people, not as evidence that they prefer anything. Full tables: `results/*.md`, raw: `results/*.json`.

Behaviours:
- **chatbot**: answers every human message (one interactive request each), FIFO.
- **observer**: reads each channel every 2 minutes in one request; answers mentions, welcomes, moderates, helps
  stalled questions half the time, contributes 5% of batches. FIFO.
- **entity**: CPU intake and observer, activity manager, thinking separated from speaking, background
  understanding / consolidation / research, conversational and compute budgets; EAS scheduling (priority, pausing,
  cost-based state admission). **entity-fifo**: the same entity on today's FIFO scheduler.
- **entity-busy**: a "hungry mind" that fills spare GPU with its own research (4 at once, compute budget 95%).

## Round 1 headline (10 seeds, rerun after the PR 38 review fixes)

| metric | chatbot 1x | observer 1x | entity 1x | chatbot 8x | observer 8x | entity 8x | entity-busy 8x | entity-busy-fifo 8x |
|---|---|---|---|---|---|---|---|---|
| GPU busy % | 8.3 | 1.2 | 2.6 | 77.8 | 6.3 | 8.6 | 72.7 | 75.6 |
| GPU s per 1K messages | 1218 | 201 | 432 | 1688 | 145 | 199 | 1683 | 1751 |
| direct question answer p50 / p95 s | 1.9 / 2.5 | 86.2 / 115.2 | 2.0 / 2.3 | 184.1 / 6966.5 | 87.1 / 121.1 | 2.1 / 2.6 | 2.4 / 6.7 | 15.0 / 59.4 |
| interactive TTFT p95 s | 2.8 | 2.6 | 0.5 | 7243.6 | 8.3 | 0.6 | 0.6 | 54.4 |
| direct questions answered within patience | 100% | 71% | 88% | 42% | 72% | 92% | 92% | 90% |
| bot posts per 100 human messages | 99.7 | 4.3 | 4.1 | 81.5 | 4.0 | 2.4 | 2.5 | 2.5 |
| posts people engaged with | 16% | 55% | 82% | 10% | 56% | 79% | 80% | 79% |
| unwanted posts | 85% | 21% | 2% | 94% | 19% | 5% | 5% | 5% |
| thoughts kept to itself | - | - | 69% | - | - | 90% | 90% | 90% |
| research tokens (own agenda) | - | - | 13K | - | - | 12K | 1.15M | 0.86M |
| enjoyment index (model) | -64.21 | 0.66 | 1.64 | -124.45 | 2.18 | 3.00 | 3.08 | 3.06 |

The round-1 findings hold with 10 seeds and after the review fixes: the chatbot collapses under bursts (spam floods,
one-person bursts) once the server grows; the observer is cheap but answers direct questions after ~90 s; the entity
posts as rarely as the observer, ~80% of its posts are engaged with, and it keeps 69-90% of its thoughts to itself
(more at 8x now that `consider` is background work that yields). EAS vs FIFO only matters for the hungry entity:
direct p95 6.7 s vs 59.4 s at 8x, with **more** research done (1.15M vs 0.86M tokens).

## Round 2

### A. Conversation state as a resource: more live conversations than slots

16 channels, 4x load, 10 seeds (`results/stress16-*.md`). Policies: `lru` (no protection), `age` (round 1's
10-minute rule), `cost` (expected rebuild cost x P(alive)), and `cost` + host-RAM spill of evicted states (proposed).

| 8 slots, entity-busy | lru | age (10 min) | cost | cost + spill (modelled) |
|---|---|---|---|---|
| direct answer p50 / p95 s | 6.0 / 20.7 | 2.2 / 17.8 | 2.1 / 17.8 | 2.1 / 3.4 |
| interactive TTFT p95 s | 14.4 | 14.7 | 14.9 | 1.5 |
| history tokens rebuilt | 2.68M | 547K | 253K | 1.6K |
| research tokens | 420K | 102K | 44K | 41K |
| background tokens recomputed after eviction | 12K | 0 | 0 | 0 |

Rerun after the PR 38 review fixes (section "Review fixes" below): background can no longer take a warm slot by
sharing its key, so cost-based admission rebuilds fewer tokens than before (253K vs 0.80M) and background work
yields more. With 4 slots (entity-busy): cost alone TTFT p95 16.4 s, direct p95 19.1 s, 295K rebuilt; cost + spill
2.2 s, 4.0 s, 3.5K. With 32 channels on 4 slots (round-2 run, before the fixes, not rerun), more conversations than
the 2.5 GB host tier holds (~15): cost alone 16.4 s / 19.2 s / 1.23M rebuilt; cost + spill 9.5 s / 11.0 s / 0.24M.

**The spill columns are modelled, not measured.** The engine's ASPILL probe (scheduler thread) shows the round trip
through host RAM is lossless; its speed here is the scheduler thread's estimate (7 ms per state + 4.5 us/token,
32 KiB K/V per token, host tier 2.5 GB on the 8 GB laptop). The laptop run (run_sched3.sh spill probe) measures it.

- Pricing state by expected rebuild cost beats age and LRU (fewest rebuilds, best median answer), and it makes
  background work yield when state is scarce (research 420K -> 44K): useful work is maximised **subject to**
  responsiveness, not instead of it.
- **When protecting every warm state is impossible, no eviction rule helps**: all three leave TTFT p95 at ~15-16 s
  (a 4K-token rebuild). What would help is a cheaper place to keep state: if restoring from host RAM costs what the
  estimate says, rebuilt tokens drop ~100x and TTFT p95 returns to ~1.5-2 s, even with 16 conversations on 4 slots.
  The next limit is host RAM: past ~15 parked conversations (2.5 GB on the 8 GB laptop) thrash returns, halved.

### B. Pause / resume survival

One 2000-in / 4000-out background task (~75 s alone) while waves of conversations wake up (`pause_resume.py`,
`results/pause_resume.md`, 10 seeds).

- **Pausing preserves progress completely**: at 8 slots and 2-4 conversations per wave the task is paused 7-10
  times; pausing itself loses nothing. It finishes 1.6x (2 per wave) to 4.4-7.6x (4 per wave) slower than alone, because people go first.
- It loses work only when it is **evicted** (no free slot for a person): ~1 eviction, ~2.9K tokens recomputed at
  4 conversations per wave. Spilling the background state to host RAM removes that loss entirely.
- Overload (8 conversations per wave = 24 conversations on 8 slots): every policy collapses (FIFO TTFT p50 543 s);
  EAS + spill-all brings p50 to 6.7 s, p95 75 s. That load is beyond the GPU, but the failure mode is
  state thrash, not compute.

### C. Two budgets

| entity, 4x | talk budget: unprompted posts / hour | compute budget: autonomous GPU % of wall time |
|---|---|---|
| entity | 4.5 ±0.2 | 1.7 ±0.1 |
| entity-busy | 4.4 ±0.1 | 43.5 ±2.6 |

The hungry entity uses 25x more compute on its own agenda while speaking exactly as often: the two budgets are
independent in practice, as intended.

### D. Is the research useful?

"Research rounds later shared and engaged with" (a round counts if its topic was later posted about and someone
engaged): entity 69% at 1x, 45% at 4x, 14% at 8x; the hungry entity 67% / 41% / 11%. So most extra research is
**not** used: 1.07M research tokens at 8x does not mean 1.07M useful tokens. Quiet moments to share findings
disappear as the server gets busier. Research quality itself is not modelled (no language).

### E. Direct questions vs casual mentions

Casual @mentions (no question, 15% of conversations) are now separate from direct questions. The entity answers
direct questions with probability 0.95 and casual mentions with 0.5, briefly (`mention` class). Direct questions
answered in patience: 91-93%; casual mentions answered quickly: about half of what the chatbot / observer answer,
with no penalty for the ones it lets pass (an assumption for the live trial to test).

### F. Speaking more or less (judge probabilities x0.25 .. x4, entity, 1x)

| scale | enjoyment | posts engaged | stalled questions helped | posts / 100 msgs |
|---|---|---|---|---|
| 0.25 | 1.06 | 79% | 8% | 3.0 |
| 0.5 | 1.37 | 80% | 14% | 3.8 |
| 1 | 1.55 | 80% | 21% | 4.3 |
| 2 | 1.72 | 79% | 30% | 4.8 |
| 4 | 1.64 | 77% | 31% | 4.8 |

Above 2x, the hourly budget and cooldown cap it. In this model a very low participation rate is not better.

### Sensitivity: a forgiving community

With annoyance x0.25 and interruptions engaged 3x as often (`results/tolerant.md`), the chatbot's enjoyment index at
1x is 1.32 ±0.74 (entity 1.63, observer 1.07): its very negative score in the main table is the annoyance
assumption. Its collapse under load does not depend on the user model (4x: -3.6 vs entity 2.7).

## Round 3: the real resident instead of the simulated entity (2026-12-13)

The synthetic social layer (community.py + policies.Entity) is replaced by the shared-chat thread's resident and its
day loop (experiments/sharedchat, PR 37 c19ce09: presence, activity curve, threads, commitments, pursuits, held
mentions), wired to EAS through its eas_bridge. `resident_trace.py` runs it on the thread's scripted communities and
records every model call as a request (class, priority, rank, deadline from activity.py; persona tokens = reusable
prefix; the rest of the prompt is fresh each call). `trace_sim.py` replays such a trace through the same GPU timing
model, FIFO vs EAS, for populations of residents sharing one GPU (r0..rN-1 of one 256-resident trace, 3 days, last day
idle). The round-1/2 simulation stays as the regression benchmark. Timing model and scripted humans, not measurements.

**What one resident costs.** About 11 model calls a day (33 in 3 days on ~130 human messages a day: 10 direct
answers, 9 research steps, 7 private reflections, 4 welcomes, 3 contributions), each a ~190-token persona + ~250
tokens + 40 generated. That is far lighter than the round-1 entity, which re-read growing channel histories and ran
long research jobs: the resident's research is a pursuit of one 80-token step at a time.

| residents on one 1060 (8 slots) | GPU busy % | interactive TTFT p50 / p95 s (FIFO) | (EAS) | background TTFT p95 s FIFO / EAS |
|---|---|---|---|---|
| 1 | 0.02 | 1.0 / 1.4 | 1.0 / 1.4 | 0.6 / 0.6 |
| 16 | 0.4 | 1.1 / 2.0 | 1.1 / 2.0 | 1.2 / 61 |
| 64 | 1.8 | 1.3 / 2.1 | 1.3 / 2.0 | 1.5 / 61 |
| 256 | 7.5 | 1.6 / 2.5 | 1.6 / 2.3 | 2.2 / 62 |

(`results/resident-pop-j30.md`; each resident's timeline shifted by a fixed random offset within +-30 min, because the
scripted communities otherwise share exact join times. Direct answers met their 3-minute deadline in every run.)

- **The GPU is not the constraint for this resident.** 256 residents keep the 1060 7.5% busy with interactive p95
  ~2.5 s. Scheduling policy barely matters for people (2.5 vs 2.3 s at 256); what EAS was built for, an entity
  filling spare GPU with long background work, does not happen with this resident's design.
- **EAS's warm-state protection costs background a full minute for nothing here.** Background requests wait the
  60 s starvation bound (serve.py's default) to avoid displacing a persona state that costs ~0.65 s to rebuild, while
  the GPU is >90% idle. The admission rule prices the rebuild but not the wait; it should also weigh the delay it
  imposes (or relax when no interactive work is queued). Same rule in serve.py `--agent-policy`; told the scheduler
  thread. Fixed in the model: an idle GPU now wakes at the bound (before, background waited for the next arrival).
  The scheduler thread added `--agent-bg-wait-weight W` (qzjcry b35c706: displace once expected rebuild <=
  500 ms + W x ms waited). Model, 256 residents: background p95 61.7 s (W=0) -> 13.8 (0.1) -> 6.5 (0.25) -> 3.2 s
  (1), interactive p95 unchanged (2.31-2.33 s). On the round-1 hungry trace (47% busy, 4K-token channel states)
  W=1 thrashes (interactive p95 0.57 -> 14.5 s, rebuilt 32K -> 2.49M tokens); W=0.25 stays safe (0.58 s, 76K).
  Recommendation: W ~0.25 (`results/resident-pop-j30-w*.md`, `results/hungry-wait-weight.md`).
- **Synchronised schedules are the real risk.** Without the offsets (`results/resident-pop-lockstep.md`), identical
  scripted joins and the resident's fixed 08:00 pursuit step arrive at the same second for every resident:
  interactive p95 156 s (FIFO) / 158 s (EAS) at 256 residents, at 7% average busy. A burst of interactive work cannot
  be fixed by priority; the 08:00 herd is a property of the resident (fixed-hour daily work) and needs per-resident
  jitter. Told the shared-chat thread.
- Fewer slots (4) change little (p95 2.6 / 2.4 s at 256). Host-RAM parking of persona states (modelled) cuts rebuilt
  tokens by a third at 256 residents (1.57M -> 1.04M) and p95 to 2.2 s: small, because each prompt is mostly fresh.

**Real GTX 1060 replay (2026-12-13 03:38-03:58Z, 3780822, run_eas_replay.sh).** The busiest interactive 10 minutes of
the 256-resident trace (`traces/resident-256-j30-w136080.jsonl`, 109 requests: 96 interactive, of which 26 direct,
and 13 background), replayed in real time against serve.py `--agents 8 --agent-ctx 8192`. Same window and engine
config for both arms: today's slot rule, then `--agent-policy` (wait weight 0, the default then). 0 failed and 0
unfinished in both. Measured:

| group | TTFT p50 / p95 s, today's rule | with --agent-policy | total p95 s, today -> policy |
|---|---|---|---|
| interactive (96) | 1.36 / 5.03 | 1.55 / 4.52 | 7.2 -> 5.7 |
| direct answers (26, part of interactive) | 2.56 / 6.59 | 2.23 / 5.23 | 7.7 -> 6.8 |
| background (13) | 2.49 / 4.43 | 3.53 / 70.2 | 6.4 -> 70.9 |

- The policy trims the interactive tail (direct p95 6.6 -> 5.2 s, total p95 7.2 -> 5.7 s) at equal throughput; the
  median interactive TTFT is 0.2 s higher. One 10-minute window, one run: a direction, not a settled difference.
- **The background starvation found in the model is real**: with wait weight 0, background waits out the 60 s bound
  (p95 70 s) on a mostly idle GPU. Next real check: the same window with `--agent-bg-wait-weight 0.25`, which the
  model says brings background to a few seconds with no interactive cost.
- Real interactive p95 (4.5-5 s) is about twice the model's ~2.5 s for the whole 3 days: this window is the busiest
  one, and real prefill of fresh ~500-token prompts is slower than the model's cost table. Worth calibrating.

What this means for Phase 4 (EAS + CCI): a population of residents is cheap and bursty, not compute-bound. Most of
each call is a fresh prompt, and residents share no context, so the reuse CCI can find is the persona prefix within
a resident and identical instructions across residents, not long shared histories. See
`/mnt/project-files/papers/eas-cci-phase4.md`.

## Real-engine replay of the hungry entity (laptop, 2026-12-13 04:37Z, run_sched_all.sh part C)

`traces/hungry-4x-seed1.jsonl`, window 17280 + 360 s (77 requests per arm: 10 interactive, of which 6 direct;
67 background, of which 32 research), replayed in real time against serve.py `--agents 8 --agent-ctx 8192` on the
GTX 1060, first with today's slot rule, then with `--agent-policy` (wait weight 0). Same arrivals and engine config.
0 failed and 0 unfinished in both arms; both generated the same 7,933 tokens. Measured:

| group (n) | TTFT p50 / p95 s, today's rule | with --agent-policy | total p50 / p95 s, today -> policy |
|---|---|---|---|
| interactive (10) | 460.9 / 518.9 | 1.11 / 86.2 | 461 / 520 -> 1.3 / 86.9 |
| direct answers (6) | 460.9 / 518.9 | 1.11 / 14.4 | 461 / 520 -> 1.3 / 16.5 |
| background (67) | 276.4 / 535.9 | 65.2 / 211.6 | 309 / 536 -> 89 / 237 |
| research (32) | 148.5 / 429.3 | 94.7 / 267.6 | 187 / 449 -> 138 / 278 |

Window throughput: 10.6 tok/s with today's rule, 14.4 tok/s with the policy. The window's work finishes sooner,
because the policy keeps warm channel states and avoids rebuilding 4K-token histories.

- **This is the round-1 prediction, now measured.** When the entity fills the GPU with its own background work,
  today's slot rule makes people wait 7-9 minutes for an answer. With the policy, the median answer starts in 1.1 s,
  and background work finishes sooner too (p50 309 -> 89 s).
- **Why interactive p95 is still 86 s (likely; check below).** With n = 10, p95 is the single worst request. In this
  window every interactive request after the first follows background `understand` requests in the same channel. The
  replay serves each conversation's requests in order, one at a time, because each extends the channel's history
  (review fix E). So an interactive request cannot start until the `understand` requests queued before it in its
  channel have finished. Under the policy those wait for the GPU (background p50 65 s), and the interactive request
  inherits that wait. The scheduler cannot help, because the request has not reached it yet. Direct answers do better
  (p95 14 s), but they queue behind the same steps. The 86 s request is probably one of the 3 `consider` or
  1 `community` requests: this trace predates `consider` becoming background, so it is still labelled interactive.
  - **Checked (eas.json, per request):** the worst request is a `consider` in #tech whose queue_wait (time before
    the replay could send it) was 85.6 s of its 86.2 s TTFT; the other `consider` waited 17.9 of 18.7 s. Once sent,
    every interactive request started within 1.1 s, except the window's first direct answer (14.4 s, queue_wait 0):
    that is the cold prefill of its channel's 4K-token history, a rebuild rather than scheduling.
  - **The fix is in the entity, not the scheduler.** `understand` updates the entity's memory, so it should not sit
    in front of an answer in the channel's history. Either give it its own state key (memory, not the channel
    conversation), or let an interactive request skip or cancel pending `understand` steps in its channel. That is a
    client and EAS change; serve.py needs nothing.
- Background still waits out the 60 s bound (wait weight 0), as in the resident replay. The `--agent-bg-wait-weight`
  check (0.25) is the next real run, after review.

## Limitations

Timing model, not engine measurements; synthetic community; hand-set user model; no generated language (research
quality, answer quality unmodelled); one evening per seed (no multi-day memory effects); spill costs modelled (lossless round trip confirmed by the
engine probe, speed not yet measured).

## Review fixes (PR 38 review)

- `consider` is pausable background (rank 2), not interactive.
- No same-key bypass: background may not take any slot holding a warm conversation state, including its own key's.
- The talk budget is reserved when an unprompted post is accepted and released if it is cancelled (no overspend from
  posts in flight, no lost budget from cancelled ones).
- A question counts as answered only by a reply to it (reply_to), not by any later message in the channel.
- The replay serves each conversation's requests in order (histories never interleave); TTFT counts from arrival.
- One id end to end, conforming to the shared activity contract (activity/1.0, PR 40): `request_id` =
  `req_eas_<n>` (also used for POST /v1/cancel), `activity_id` = `act_eas_<n>`, integer `rank` 0-9, no cost
  estimates or cancel field in the request; serve.py's `keep` (false for one-shot research/consolidation) is sent as
  an extra body field. `test_requests_and_records_conform_to_activity_contract` validates requests, chat bodies and
  activity records against the shared schemas when experiments/contracts is present.

## Real-engine replay (ready, needs the laptop)

`eas_replay.py` replays a trace (`run_sim.py --trace`, e.g. `traces/hungry-4x-seed1.jsonl`) against a running
serve.py in real time, one message history per conversation, served in order (so slot reuse behaves as modelled),
with the activity metadata in each request. It records TTFT from arrival, total time and generated tokens per class,
and counts requests still running `--drain` s after the window as starved. serve.py honours the fields with
`--agent-policy` (scheduler step 3, qzjcry 9bdc9d2) and ignores them without it. `run_eas_replay.sh` runs the same
window twice with identical arrivals and the same engine configuration (`--agents 8 --agent-ctx 8192`): baseline =
no `--agent-policy` (today's slot rule), EAS = `--agent-policy`. Checked in the cloud against serve.py with the fake
engine (fixed there: first prompts larger than the agent context are capped and counted; a stream that ends without
a finish reason counts as failed). Not run on the GPU yet.
