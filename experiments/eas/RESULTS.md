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

## Round 1 headline (now 10 seeds)

| metric | chatbot 1x | observer 1x | entity 1x | chatbot 8x | observer 8x | entity 8x | entity-busy 8x | entity-busy-fifo 8x |
|---|---|---|---|---|---|---|---|---|
| GPU busy % | 7.9 | 1.1 | 2.5 | 76.4 | 5.7 | 7.7 | 68.7 | 71.8 |
| GPU s per 1K messages | 1209 | 199 | 447 | 1727 | 139 | 187 | 1667 | 1742 |
| direct question answer p50 / p95 s | 1.9 / 2.3 | 90 / 114 | 2.0 / 2.3 | 183 / 6319 | 85 / 122 | 2.1 / 2.6 | 2.4 / 6.6 ±0.0 | 11.3 / 57.8 ±2.9 |
| interactive TTFT p95 s | 1.2 | 2.3 | 0.5 | 6526 | 7.8 | 0.6 | 0.6 | 49.5 |
| direct questions answered within patience | 100% | 76% | 91% | 43% | 73% | 93% | 93% | 90% |
| bot posts per 100 human messages | 99.7 | 4.2 | 4.3 | 83 | 3.1 | 2.6 | 2.6 | 2.6 |
| posts people engaged with | 16% | 57% | 80% ±4 | 11% | 57% | 79% | 79% | 79% |
| unwanted posts | 84% | 21% | 8% ±2 | 93% | 15% | 5% | 5% | 4% |
| thoughts kept to itself | - | - | 65% | - | - | 81% | 81% | 82% |
| research tokens (own agenda) | - | - | 13K | - | - | 12K | 1.07M ±0.03 | 0.86M ±0.03 |
| enjoyment index (model) | -60 | 0.7 | 1.55 ±0.16 | -120 | 1.8 | 3.0 | 3.1 | 3.1 |

The round-1 findings hold with 10 seeds and tight intervals: the chatbot collapses under bursts (spam floods, one-person
bursts) once the server grows; the observer is cheap but answers direct questions after ~90 s; the entity posts as
rarely as the observer, 80% of its posts are engaged with, and it keeps 65-82% of its thoughts to itself. EAS vs FIFO
only matters for the hungry entity: direct p95 6.6 s vs 57.8 s at 8x, with **more** research done (1.07M vs 0.86M).

## Round 2

### A. Conversation state as a resource: more live conversations than slots

16 channels, 4x load, 10 seeds (`results/stress16-*.md`). Policies: `lru` (no protection), `age` (round 1's
10-minute rule), `cost` (expected rebuild cost x P(alive)), and `cost` + host-RAM spill of evicted states (proposed).

| 8 slots, entity-busy | lru | age (10 min) | cost | cost + spill |
|---|---|---|---|---|
| direct answer p50 / p95 s | 6.3 / 21.7 | 2.2 / 18.2 | 2.2 / 17.5 | 2.1 / 3.2 |
| interactive TTFT p95 s | 14.7 | 14.6 | 14.8 | 0.8 |
| history tokens rebuilt | 2.73M | 0.95M | 0.80M | 5.8K |
| research tokens | 404K | 156K | 66K | 68K |
| background tokens recomputed after eviction | 44K | 0.6K | 1.3K | 0.1K |

With 4 slots (entity-busy): cost alone TTFT p95 20.7 s, direct p95 21.1 s, 1.47M tokens rebuilt; cost + spill
1.2 s, 3.5 s, 14K. With 32 channels on 4 slots, more conversations than the 2.5 GB host tier holds (~15):
cost alone 16.4 s / 19.2 s / 1.23M rebuilt; cost + spill 9.5 s / 11.0 s / 0.24M. Spill costs here use the
scheduler thread's laptop estimate (7 ms per state + 4.5 us/token, 32 KiB K/V per token, host tier 2.5 GB);
the 8-slot spill column above uses the same.

- Pricing state by expected rebuild cost beats age and LRU (fewest rebuilds, best median answer), and it makes
  background work yield when state is scarce (research 404K -> 66K): useful work is maximised **subject to**
  responsiveness, not instead of it.
- **When protecting every warm state is impossible, no eviction rule helps**: all three leave TTFT p95 at ~15-20 s
  (a 4K-token rebuild). What helps is a cheaper place to keep state: restoring a spilled state from host RAM instead
  of rebuilding it cuts rebuilt tokens ~100x and brings TTFT p95 back to ~1 s, even with 16 conversations on 4 slots.
  The next limit is host RAM: past ~15 parked conversations (2.5 GB on the 8 GB laptop) thrash returns, halved.
  Feasible with existing engine parts (scheduler thread); restore bandwidth is the thing for the laptop to measure.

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

## Limitations

Timing model, not engine measurements; synthetic community; hand-set user model; no generated language (research
quality, answer quality unmodelled); one evening per seed (no multi-day memory effects); spill costs assumed.

## Real-engine replay (ready, needs the laptop)

`eas_replay.py` replays a trace (`run_sim.py --trace`, e.g. `traces/hungry-4x-seed1.jsonl`, busiest 10 minutes =
113 requests: 51 understand, 49 research, 7 direct, ...) against a running serve.py in real time, one message history
per conversation (so slot reuse behaves as modelled), with the EAS fields in each request. It records TTFT, total
time and generated tokens per class. serve.py ignores the EAS fields today, so a run now is the FIFO baseline;
the same command after scheduler step 3 is the comparison, with identical arrivals. Tested in the cloud against
serve.py with the fake engine (`--agents 4`). Not run on the GPU yet.
