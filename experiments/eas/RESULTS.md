# EAS experiment: chatbot vs batched observer vs persistent entity (simulated Discord community)

`python3 run_sim.py` (stdlib only, ~75 s on one CPU core). Mean of seeds 1-3; one simulated 8-hour evening each.
Load 1x is a 30-member server (~1.8K human messages per evening); 4x and 8x scale conversations, arguments and joins
(~6.8K and ~13K messages). GPU = timing model of the 9B agent engine on the GTX 1060 (8 slots), not measurements.
Quality = hand-set user model (DESIGN.md section 6), not real people. Full tables: `results/*.md`, raw: `results/*.json`.

Behaviours:
- **chatbot**: answers every human message (one interactive request each), FIFO.
- **observer**: reads each channel every 2 minutes in one request; answers mentions, welcomes, moderates, helps
  stalled questions half the time, contributes 5% of batches. FIFO.
- **entity**: CPU intake and observer, activity manager, thinking separated from speaking, background
  understanding / consolidation / research, conversational budget; EAS scheduling (priority, pausing, state-aware
  admission). **entity-fifo**: the same entity on today's FIFO scheduler.
- **entity-busy**: a "hungry mind" that fills spare GPU with its own research (4 at once, starts below 95% busy).

## Headline table (load 1x and 8x)

| metric | chatbot 1x | observer 1x | entity 1x | chatbot 8x | observer 8x | entity 8x | entity-busy 8x | entity-busy-fifo 8x |
|---|---|---|---|---|---|---|---|---|
| GPU busy % | 8.3 | 1.1 | 2.7 | 78.0 | 5.7 | 7.8 | 69.8 | 72.7 |
| GPU s per 1K messages | 1228 | 200 | 462 | 1724 | 136 | 184 | 1661 | 1729 |
| inference requests per 1K messages | 997 | 225 | 302 | 997 | 110 | 214 | 355 | 314 |
| share of GPU on its own background work | 0 | 0 | 77% | 0 | 0 | 73% | 97% | 94% |
| direct question answer p50 / p95 s | 1.9 / 2.3 | 84 / 115 | 2.0 / 2.3 | 196 / 6566 | 82 / 120 | 2.1 / 2.6 | 2.3 / 6.6 | 9.6 / 59 |
| interactive TTFT p95 s | 1.2 | 2.6 | 0.5 | 6781 | 8.0 | 0.6 | 0.6 | 48 |
| direct questions answered within the asker's patience | 100% | 77% | 91% | 43% | 74% | 90% | 91% | 89% |
| bot posts per 100 human messages | 99.7 | 3.9 | 4.1 | 83 | 2.5 | 2.1 | 2.2 | 2.2 |
| posts people engaged with | 17% | 54% | 82% | 11% | 61% | 81% | 82% | 82% |
| unwanted posts (interruptions, stale, spam/noise replies, repeats, fuelling arguments) | 84% | 27% | 5% | 94% | 19% | 7% | 6% | 6% |
| arguments moderated in time / never | 3 / 0 of 3 | 3 / 0 | 3 / 0 | 9 / 4 of 24 | 23 / 0.3 | 23 / 0.7 | 24 / 0 | 24 / 0.3 |
| own-initiative posts people engaged with | 0 | 0 | 14.7 | 0 | 0 | 1.3 | 2.3 | 2.3 |
| thoughts it kept to itself | - | - | 66% | - | - | 83% | 83% | 85% |
| research tokens (its own agenda) | - | - | 13K | - | - | 13K | 1.10M | 0.90M |
| enjoyment index (model) | -63 | 0.4 | 1.6 | -126 | 1.3 | 2.6 | 2.7 | 2.6 |

## Findings

1. **A 30-member server is easy for the 1060.** Even the answer-everything chatbot keeps the GPU 8% busy at 1x.
   The entity uses 2.7%, and 77% of that is its own background work (understanding, consolidation, research). So
   on this hardware the question is not "can it keep up" but "what should it do with 90%+ idle GPU".
2. **Answering everything does not scale, mostly because of bursts.** At 4x the chatbot's direct-answer p95 is 7
   minutes and at 8x almost 2 hours: spam floods and one-person bursts put dozens of requests in a FIFO queue at
   once. The entity handles floods on the CPU (governance action, no inference) and groups bursts into one
   understanding update, so its direct-answer p95 stays 2.6 s at 8x on 8% GPU.
3. **The batched observer is the cheapest but feels slow**: direct questions wait 84 s median (its batch period),
   and a quarter of askers give up. Its posts are well received (54-61% engaged) because it speaks rarely.
4. **Thinking without speaking works as intended in the model**: the entity keeps 66-83% of its thoughts to itself,
   posts about as rarely as the observer (2-4 per 100 messages), but 82% of its posts are engaged with and 5-7%
   unwanted (observer 19-27%, chatbot 84-94%).
5. **EAS scheduling matters exactly when the entity uses spare capacity for itself.** With a modest agenda the GPU is
   idle and FIFO vs EAS makes no difference (entity vs entity-fifo). With a hungry agenda filling the GPU to 70%:
   EAS keeps direct answers at p95 6.6 s and interactive TTFT at 0.6 s, against 59 s and 48 s on FIFO, **and** it
   gets more of its own research done (1.10M vs 0.90M tokens). Pausing background work is free (state stays in
   place), so people never wait for the entity's own projects.
6. **Warm conversation state is the scarce resource, not GPU time.** The first EAS version without state-aware
   admission let research evict channel states; direct answers then paid 4K-token rebuilds (TTFT p95 14 s at 4x).
   Rule added: background work may not evict a conversation that was active in the last 10 minutes. This is a
   concrete request for the scheduler's step 3.
7. **Own initiative depends on quiet moments.** The entity starts ~15 well-received conversations of its own per
   evening at 1x, falling to ~1-2 at 8x where channels are rarely quiet. Its agenda keeps growing; it waits.

## Sensitivity checks

- **Forgiving community** (annoyance x0.25, interruptions engaged 3x as often; `results/tolerant.md`): at 1x the
  chatbot's enjoyment index rises from -63 to 1.35 (entity 1.65, observer 1.03). So its very negative score is the
  annoyance assumption; its collapse under load (finding 2) does not depend on the user model.
- **Speaking more or less** (judge probabilities x0.25 / 0.5 / 1 / 2 / 4, entity only, 1x; `results/judge*.md`):
  enjoyment 1.24 / 1.54 / 1.60 / 1.78 / 1.81; posts engaged 89 / 86 / 82 / 80 / 81%; stalled questions helped
  7 / 12 / 19 / 36 / 35%. Speaking less makes each post better received but helps fewer people; above 2x the hourly
  budget and the cooldown cap it. In this model a very low participation rate is not better; the budget, not the
  dice, does most of the work. The live trial should test x1 and x2.
- **Direct questions**: the entity answers a mention with probability 0.9 (the user's 70-90% "doesn't have to
  respond" range); each skip counts as an unanswered question here (91% in patience vs the chatbot's 100% at 1x).
  Whether skipping some mentions reads as personality or as neglect is a question for the live trial.

## Limitations

Timing model, not engine measurements; synthetic community; hand-set user model; no generated language; one
8-hour evening per seed (no multi-day memory effects). The comparison is fair in the sense that all behaviours share
the community, the GPU model and the scoring; it is not evidence about real people.

## Next

- Scheduler thread (step 3): `priority`, `class`, `rank`, `deadline_ms`, `pausable`, cancel by handle, background
  paused during interactive decode, and state-aware admission (finding 6).
- Shared-chat thread: its intake / observer / social decision engine replace this stand-in; `ActivityManager` is the
  layer it hands activities to.
- Laptop check, once step 3 has `priority: background`: replay the 4x "hungry" trace against the real engine
  (time-compressed, ~10 minutes) and compare direct-answer latency with and without background priority.
