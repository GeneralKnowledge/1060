# Entity Activity Scheduling (EAS): design

Thread "Design entity activity scheduling", 2026-12-12. Branch `claude/project-thread-ek8nr5` (on top of the
scheduler thread's `qzjcry`). Code: `experiments/eas/`. Results: [RESULTS.md](RESULTS.md).

## 1. The separation

| Layer | Decides | Lives in |
|---|---|---|
| Persistent entity | **What it wants**: identity, personality, goals, memory of people and lore, social awareness | shared-chat thread (digital resident), Memory Steward (archive + typed memory), continuous-mind ideas |
| **Activity manager (EAS)** | **What deserves attention now**: turns events and wants into activities with a class, deadline, cost, output and cancel condition; keeps the agenda; enforces conversational budgets; starts its own work only on spare capacity | this track (`activity.py`) |
| Inference scheduler | **How compute is used**: admission, priority, pausing, HRRN, token budgets, concurrency | scheduler thread, step 3 (`qzjcry`) |
| Engine | Shared weights, agent slots, DeltaNet states, KV cache | 9B agent engine |

The scheduler never learns why an activity exists; the entity never chooses widths or slots. The contract between
them is one request (section 4).

## 2. Activities

An activity is a unit of the entity's own work. Every activity declares its **output**, so that thinking and
speaking are separate operations:

- `thought`: a judgement or idea. Never reaches the chat by itself.
- `post`: a message. Created only after the social judge says yes to a thought, or for direct questions,
  welcomes and moderation.
- `memory`: an update to its understanding, people/lore memory, or agenda.
- `action`: a governance action (delete spam, timeout, create a room) taken through the shared-chat thread's
  authority table. Spam floods are handled entirely on the CPU this way: no inference at all.

Classes and starting priorities (the user's table; lower = more urgent). Not rigid: an argument with 5+ heated
messages becomes an emergency (rank 0) and outranks an ordinary question; deadline pressure and waiting time lift
any activity (deadline < 30 s: -0.5, overdue: -1, waiting: up to -1 after 10 min).

| Class | Rank | Scheduler priority | Pausable | Output | Example trigger |
|---|---|---|---|---|---|
| direct | 0 | interactive | no | post | someone mentions it with a question |
| moderation | 1 (0 emergency) | interactive | no | post / action | 3+ heated messages between a pair in 3 min |
| community | 1 | interactive | no | post / action | a member joins; a topic outgrows its room |
| participate | 1 | interactive | no | post | the judge said yes to a thought |
| consider | 1 | interactive | yes | thought | a question nobody answered for 60 s; a lively topic it likes |
| understand | 2 | background | yes | memory | 120 new tokens in a channel (continuous, light) |
| initiative | 2 | background | yes | thought | an agenda item is ready and a channel is quiet with interested people online |
| consolidate | 3 | background | yes | memory | hourly, per channel with 800+ new tokens |
| research | 4 | background | yes | memory | an agenda topic crossed its interest threshold, and the GPU is spare |

Each activity also carries: a **state key** (which resident conversation / memory / research state it extends:
the slot affinity), **new tokens** (what to feed if the state is resident) and **rebuild tokens** (if it is not),
**max tokens**, a **deadline**, a **reason** (for the log and a future dashboard), and a **cancel condition**
checked by the manager (a stuck question got a human answer; the quiet moment is gone; a newer understanding
superseded this one). A cancelled activity is a correct outcome, not a failure.

## 3. The activity manager

```
events (messages, joins, reactions, presence)
   -> CPU intake: dedupe, spam floods -> governance action, noise -> archive only, burst grouping
   -> CPU observer: per-channel flow, open questions, heated pairs, topics, people memory
   -> stage A triggers (cheap) -> activities -> ActivityManager.propose()
   -> scheduler request -> engine
   -> on done: thought -> SocialJudge (stage B) -> maybe a 'participate' post activity
```

`ActivityManager.propose(activity, now)` accepts or refuses. Refusals are decisions:
- **Conversational budget**: at most 6 unprompted posts an hour (all channels); per channel a 5-minute cooldown
  and a soft cap of 20% of recent messages are applied by the judge.
- **Spare capacity** for opportunistic work: research starts only if the scheduler's busy share (ATEL) is below a
  threshold and no interactive request waits, and only `appetite` research activities at once.

The **agenda** (`AgendaItem`: topic, interest, state noticed -> researching -> ready -> shared -> revisit) is the
entity's continuity between interactions. Interest grows from what it observes, weighted by its own taste (drawn
from its seed, drifting with experience: nothing authored, as the continuous-mind principles require), and from
thoughts it decided not to say. Every agenda tick (15 s) asks the user's five questions: anything unfinished
(noticed items above threshold)? anything interesting happened (interest crossed a threshold)? an opportunity to
do something useful (a ready item, a quiet channel with interested people online)? enough spare compute (busy
share)? would doing this interrupt people (flow, cooldown, share)?

`SocialJudge.decide(kind, flow, since_last_post, bot_share)` is stage B: a score times controlled randomness
(direct 0.9, stuck 0.5, agenda 0.5, interesting 0.15, ordinary 0.03, burst 0; x0.2 if people are talking to each
other; x0.2 inside the cooldown; 0 above the share cap). It is a stand-in with the same inputs and output as the
shared-chat thread's social decision engine, which replaces it.

## 4. The scheduler request (`Activity.to_request()`)

```json
{"messages": "...", "max_tokens": 600,
 "conversation": "res:gpus",
 "priority": "background", "class": "research", "rank": 4,
 "deadline_ms": null, "pausable": true,
 "est_prompt": 1200, "est_rebuild": 0,
 "cancel": "eas:42"}
```

| Field | Exists today | Needed from the scheduler (step 3) |
|---|---|---|
| `conversation` (slot affinity) | yes: longest-common-prefix slot choice in serve.py | keep |
| `priority` interactive / background | no | the field the scheduler thread agreed to add for the Memory Steward |
| `class` | no | per-class telemetry (ATEL split) |
| `rank`, `deadline_ms` | no | order within a priority; HRRN aging can start from rank |
| `pausable` | no | leave out of passes while interactive work runs; state stays in place |
| `cancel` | partly: ASTOP per agent | cancel by handle from the client; on the EAS side `cancel_if(now) -> reason | None`, checked by `ActivityManager.check_cancel` before a request runs and while it runs |
| state-aware admission | no | **new requirement from the simulation**: background work must not evict a warm conversation state (section 5) |

## 5. Scheduler rules the simulation supports

Simulated on a pass-level timing model of the 9B agent engine (`gpu_sim.py`: the scheduler thread's cost table,
8 agent slots, free pausing, rebuild on eviction). In "eas" mode:
1. Admission by effective rank, interactive first.
2. Background decoders are left out of passes while any interactive request runs (prefill or decode). Pausing
   only in prefill was tried: median direct latency 3.9 s vs 2.5 s at 8x load, same research done.
3. Prefill columns go to the most urgent prefilling request.
4. An interactive request with no free slot evicts the least valuable background request (it recomputes later).
5. **State-aware admission**: a background request may only take a slot that is empty, holds a one-shot state
   (finished research / consolidation), or holds a conversation idle for 10+ minutes; stale duplicate copies of a
   conversation are released when a newer copy finishes. Without this rule, the "hungry" entity's research evicted
   channel states and direct answers paid 4K-token rebuilds (interactive TTFT p95 14 s at 4x load; 0.6 s with it).
   So for the entity, **slots holding warm conversation state are the scarce resource**, not GPU time.

## 6. What the simulation assumes (and does not show)

- GPU times come from a timing model, not measurements. Message tokens: 6-35 per message; replies 30-100 tokens;
  research 1200 in / 600 out.
- The community (30 members, 5 channels, 8-hour evening with a peak, 25% of conversations mention the bot once,
  12% group questions of which 30% stall, 3 arguments, 6 joins, 3 spam floods, 2 bursts from one prolific member
  per 1x) is synthetic. Load 4x / 8x scale conversations, arguments and joins.
- Interaction quality comes from a **hand-set user model** that scores every bot post against hidden ground truth
  (answered in the asker's patience? interrupted people talking to each other? stale? replied to spam? helped a
  stuck question? welcomed a newcomer in 10 min? moderated an argument in 3 min?), samples engagement, and keeps
  per-member positive / annoyance tallies. Behaviours see only observable fields with noisy cheap classifiers.
- No language is generated. Relevance is equal for all behaviours when they read context; the entity's only extra
  is memory callbacks (+0.1 engagement when it knows the person) and research-backed own-initiative posts.
- The "enjoyment index" is therefore a statement about these assumptions. Whether people enjoy the entity needs the
  live trial (5-15 people) the shared-chat thread is preparing.
