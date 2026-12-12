# Entity Activity Scheduling (EAS): design

Thread "Design entity activity scheduling", 2026-12-12. Branch `claude/project-thread-ek8nr5` (on top of the
scheduler thread's `qzjcry`). Code: `experiments/eas/`. Results: [RESULTS.md](RESULTS.md).

## 0. Socially aware compute scheduling (principles, user 2026-12-12)

Traditional inference schedulers optimise throughput, latency, token budgets and memory. This one also has to serve
an ongoing social relationship. Its job: maximise useful work subject to responsiveness constraints.

1. Human interaction has priority over autonomous work.
2. The entity's own commitments survive interruption (pause in place; spill rather than recompute if evicted).
3. Conversation state is a resource: it is kept when its expected reconstruction cost is high.
4. Spare capacity is used productively, inside a compute budget.
5. The entity does not speak merely because it has something to say (thinking and speaking have separate budgets).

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
| direct | 0 | interactive | no | post | someone asks it a direct question (answered with probability 0.95) |
| moderation | 1 (0 emergency) | interactive | no | post / action | 3+ heated messages between a pair in 3 min |
| community | 1 | interactive | no | post / action | a member joins; a topic outgrows its room |
| participate | 1 | interactive | no | post | the judge said yes to a thought |
| mention | 1 | interactive | no | post | a casual @mention with no question (answered with probability 0.5, short) |
| consider | 2 | background | yes | thought | a question nobody answered for 60 s; a lively topic it likes |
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

`ActivityManager.propose(activity, now)` accepts or refuses. Refusals are decisions. Two separate budgets:
- **Conversational budget** (`ConversationalBudget`): how often it speaks unprompted (participate / initiative
  posts): at most 6 an hour; per channel a 5-minute cooldown and a soft cap of 20% of recent messages, applied by
  the judge. Counts posts, never compute.
- **Compute budget** (`ComputeBudget`): the share of wall time the GPU may spend on work nobody asked for
  (research, initiative, consolidation), measured from per-class scheduler telemetry (default 30%; the "hungry"
  entity 95%). Never counts posts. Listening (understand) and answering people are in neither budget.
  So it can be computationally busy while socially quiet, or socially active without expensive research.
- **Spare capacity** for opportunistic work: research also needs the busy share below a threshold, no interactive
  request waiting, and fewer than `appetite` research activities running.

`cancel_if(now)` returns a reason string or None (the shared-chat resident passes its staleness checks this way);
`ActivityManager.check_cancel()` is called before a request runs and while it runs, and logs the reason.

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

## 4. The scheduler request (`Activity.to_request()`), activity/1.0

Requests conform to the shared activity contract (PR 40, `experiments/contracts`, `activity.schema.json`
`#/$defs/request_metadata`); the scheduler honours them with `serve.py --agent-policy` (step 3, qzjcry) and ignores
them without it.

```json
{"model": "bonsai", "messages": [...], "max_tokens": 600,
 "request_id": "req_eas_0042", "activity_id": "act_eas_0042",
 "priority": "background", "class": "research", "rank": 4,
 "deadline_ms": null, "pausable": true, "conversation": "res:gpus",
 "keep": false}
```

| Field | Meaning | Scheduler (step 3, `--agent-policy`) |
|---|---|---|
| `request_id` | `req_eas_<n>`: one handle from the activity to the server | echoed; POST /v1/cancel {request_id} -> completed / accepted / too_late / unknown |
| `activity_id` | `act_eas_<n>`: the activity record this request belongs to | reported |
| `conversation` | slot affinity: reuse the resident state | longest-common-prefix slot choice, cost-based admission |
| `priority` | interactive / background | background served only when no interactive work waits, paused while it runs |
| `class` | shared class list (direct ... research, tool) | per-class telemetry (ATEL split) |
| `rank` | integer 0-9, order within a priority | HRRN aging starts from rank |
| `deadline_ms` | from arrival, or null | ordering |
| `pausable` | may be left out of passes; state stays in place | yes |
| `keep` (serve.py extra, not metadata) | false for one-shot research / consolidation | a finished one-shot state costs 0 to displace |

Cancellation is not a request field: EAS asks `cancel_if(now) -> reason | None` (via
`ActivityManager.check_cancel`) before and while a request runs, then `ServeClient.cancel()` posts the request_id to
/v1/cancel. Cost estimates (`est_gpu_ms`) stay inside EAS. `Activity.to_record()` gives the activity record
(`#/$defs/activity`: state proposed -> queued -> done / cancelled with `cancel_reason`). The talk unit of an unprompted
post is reserved when the activity is accepted and released if it is cancelled.

Still open on the scheduler side: the host-RAM state tier (spill an evicted state to host RAM and restore it instead
of rebuilding; section 5). The ASPILL probe confirms the round trip is lossless; its speed is modelled here and
measured by the laptop bundle.

## 5. Scheduler rules the simulation supports

Simulated on a pass-level timing model of the 9B agent engine (`gpu_sim.py`: the scheduler thread's cost table,
8 agent slots, free pausing, rebuild on eviction). In "eas" mode:
1. Admission by effective rank, interactive first.
2. Background decoders are left out of passes while any interactive request runs (prefill or decode). Pausing
   only in prefill was tried: median direct latency 3.9 s vs 2.5 s at 8x load, same research done.
3. Prefill columns go to the most urgent prefilling request.
4. An interactive request with no free slot evicts the least valuable background request (it recomputes later).
5. **State-aware admission**: a background request may not displace a conversation state whose expected rebuild
   cost is high (round 1: "active in the last 10 minutes"; round 2: expected-cost rule, section 5b); stale duplicate
   copies of a conversation are released when a newer copy finishes. Without this, the "hungry" entity's research
   evicted channel states and direct answers paid 4K-token rebuilds (interactive TTFT p95 14 s at 4x load; 0.6 s
   with it). For the entity, **slots holding warm conversation state are the scarce resource**, not GPU time.

### 5b. Conversation state as a resource (round 2)

Every slot is in one of four classes: **active** (a request is running or paused on it), **warm** (idle, but its
conversation is probably still going), **cold** (probably over: reconstructible at no expected cost), **empty**.

- **Eviction cost** of a state = rebuild tokens x prefill cost x P(alive), with P(alive) = exp(-idle / max(120 s,
  3 x the conversation's own EWMA gap between uses)). A busy channel stays warm for minutes, a slow one decays faster.
- **Background admission cost**: a background request may take a slot only if displacing it costs <= 500 ms of
  expected rebuild (`BG_EVICT_MS`); otherwise it waits. Interactive requests take the slot with the lowest expected
  cost. Policies compared: `lru` (no protection), `age` (the round-1 10-minute rule), `cost` (this).
- **When protecting every warm state is impossible** (more live conversations than slots), all three policies
  thrash: requests rebuild 4K-token histories (~14 s each). No eviction rule fixes that; a cheaper tier does.
  **Host-RAM spill** (proposed, `spill="all"`): an evicted state worth keeping (~50 MB DeltaNet + conv, plus its
  K/V, 32 KiB/token) is copied to a pinned host buffer and restored instead of rebuilt. Feasible with parts the
  engine already has (pinned GPU-visible host memory from nvp_sys, k_copy between any two GPU addresses; scheduler
  thread, 21:11Z). Modelled at 7 ms per state + 4.5 us/token (~6-10 GB/s PCIe; a 4K conversation ~25 ms vs ~13 s
  to rebuild), within a **host-tier budget** of 2.5 GB (the laptop has 8 GB), LRU within it. A spill/restore
  bandwidth probe goes in the step-3 laptop bundle (the ASPILL probe already shows the round trip is lossless; the
  speed is not measured yet, so every spill number is modelled). `spill="bg"` does the same only for a running background request, so an
  evicted research job keeps its progress.
- Paused requests keep their slot: pausing is free in the model because the engine pre-allocates per-slot state
  and K/V. On the GPU, memory stays allocated while paused; the real costs to measure are restore time, host RAM
  (a 4K state is ~180 MB, so ~15 parked conversations in 2.5 GB) and any competing allocation.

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

## 7. Before integration: refinements and next experiments (user review 2026-12-12 22:05Z)

Framing: EAS manages the **continuity of an entity**, not only GPU time for requests. It is the policy layer of a
persistent multi-agent inference system; shared-tile attention (ic3som) is a candidate execution layer, host-RAM
parking the capacity layer. Kept absolutely: entity / activity manager / scheduler / engine separation, thoughts vs
posts, two independent budgets (talk and compute).

**State value.** Replace the eviction price `T_rebuild x P(alive)` with the benefit of keeping a state where it is:
`C_state = P(alive) x (T_rebuild - T_restore)`, with `T_restore` per tier (GPU-resident 0, host RAM, storage) and
**measured** state sizes per context length and architecture (K/V grows with context; recurrent state is fixed per
model), not a fixed 180 MB for a 4K conversation. The same number compares GPU residency, host RAM and later storage.

**Refinements (no redesign):**

| Area | Refinement |
|---|---|
| State management | explicit tiers: GPU-resident, host-resident, cold, reconstructible |
| Shared execution | execution width is a scheduler-visible resource, distinct from slot count: resident conversations (in VRAM) vs active (in inference) vs shared execution width (reusing the same GPU data tiles) |
| Cancellation | define what a cancel means mid-kernel and mid external tool call (finish the pass, then stop; tool effects reported, not rolled back: effect_status) |
| Research | track downstream usefulness (output used, changed a decision, superseded, worth generating), not research tokens; at 8x only 14% of research rounds were later shared and engaged with |
| Fairness | background never delays interactive work but must make progress when spare capacity exists (step 3 has a 60 s starvation bound; make it a stated guarantee) |

Long-term objective (to test, not yet implemented): maximise useful tokens per GPU memory byte transferred, subject to
interactive latency, state preservation, VRAM, host RAM and per-class compute budgets.

Layers: persistent entity (identity, memory, goals, social awareness) -> activity manager (agenda, activities, talk and
compute budgets) -> adaptive scheduler (priority, deadlines, state value, memory tiers, execution width) -> memory tiers
(VRAM: active states and shared tiles; RAM: parked states; storage: archive and cold state) -> shared-compute engine
(attention, FFN/GEMM, MTP, multi-agent decode).

**Next experiments, after tonight's approved laptop queue (not added to it):**
1. *State tier*: real GPU <-> RAM parking across context sizes: state size, GPU->host and host->GPU latency, bandwidth
   under concurrent inference, pinned-memory pressure, whether transfers stall decoding, bit-identical output after
   restore.
2. *Adaptive width*: execution widths 1, 2, 4, 8, 16 under mixed interactive/background arrivals.
3. *Joint scheduling*: state-aware admission + shared-tile execution vs the current scheduler: do they reinforce each
   other or only add up?
