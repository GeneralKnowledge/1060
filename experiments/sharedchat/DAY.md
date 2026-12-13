# The resident's day: what makes it someone who lives here

Design for the next step of the Discord resident, 2026-12-12. The question is what makes it feel like someone who
lives in the server rather than a chatbot with a memory database. The answer here is: what it does all day,
including the long stretches when nobody talks to it, and how that comes out of what it has lived through rather
than out of a personality prompt.

## 0. Baseline after your review (2026-12-12 23:57Z)

This document is the design baseline, with your changes. Where they differ from the sections below, these win.

1. **Presence is not availability.** Each person has four states, all computed cheaply and fed to the social
   decision engine as factors. None of them is a separate way to post.
   - **Present:** active in the server in the last 30 minutes.
   - **Engaged:** in a live conversation (posted in the last 3 minutes in a room where others are talking).
   - **Available:** present, not engaged elsewhere, not in a conflict or a "someone is down" room, and the target
     room is quiet.
   - **Receptive:** their history with the resident's unprompted messages (engaged with vs ignored) suggests they
     welcome it. Unknown counts as neutral.

   A "person" opportunity needs the person available and receptive.
2. **Three states**, from the learned curve:
   - **Active:** conversation, research, reflection.
   - **Resting:** cheap catch-up and occasional reflection. No initiative and no research.
   - **Sleeping:** no research, reflection or social initiative. Only monitoring.

   Direct mentions while it sleeps are **held**. When it wakes it reassesses each one and answers it if it is still
   open and still relevant (not answered by someone else, ≤ 12 h old). Urgent policy comes later. The curve needs
   **14 days** of data; until then it uses fixed hours (active 08–23, resting 23–02, sleeping 02–08).
3. **Thread lifecycle.** A thread holds:
   - the person and channel;
   - the evidence episode;
   - the topic and expected follow-up;
   - an expiry;
   - sensitivity and scope (a thread learned in a channel is only followed up there or in a shared room, never in
     a DM);
   - the last interaction;
   - a status: `open → followed_up | resolved | expired | withdrawn`. It is resolved when the person brings the
     result up themselves, and withdrawn when they say never mind or the subject turns out to be sensitive.

   There are two kinds:
   - **plan**: someone's own plan. A gentle follow-up when they're available, at most one a day per person,
     optional.
   - **commitment**: something the resident promised ("I'll look that up"). This is an obligation. It starts a
     research pursuit on the question, and it returns with the result, or honestly with "couldn't find a good
     answer". It has a higher chance of speaking and isn't subject to the daily callback cap.
4. **Research produces knowledge.** Each **ongoing pursuit** has:
   - a reason (episodes);
   - a question;
   - what it has found (attributed claims with source reliability);
   - what is unresolved;
   - its next step;
   - a stopping condition;
   - a status: active, concluded, abandoned.

   Each work session is one step: **investigate** (read a source, record the claim), **evaluate** (contradictions,
   reliability), **reflect** (update a belief and its confidence, revise an earlier opinion if the evidence says
   so), and **retain** (knowledge with provenance). A step can end with "no satisfactory answer". Only knowledge
   that is new to the group and held with enough confidence can become an intention to share. Many pursuits end
   with nothing to share.

   It **abandons** a pursuit when interest fades: the community stopped mentioning the topic and its own interest
   decayed. A pursuit spreads over days, not one session.
5. **No reply-chasing.** Initiatives are measured on six things:
   - relevance;
   - timing (in a pause, not in an exchange, conflict or vulnerable room);
   - grounding;
   - interruption;
   - repetition;
   - continuity produced (followed-up threads, delivered commitments, pursuits carried forward).

   **Respecting silence** is measured as no second unprompted post in the same room within 2 h after an ignored
   one. Being ignored lowers *how often it speaks unprompted*, per room and per person, within bounds. It never
   lowers its interests or pursuits, and it never changes its tone.

**Build order:**

| Step | What |
|---|---|
| D1 | Presence states, the activity curve and the three states, room mood |
| D2 | Threads with lifecycle and grounding |
| D3 | Interests, pursuits and intentions |
| D4 | Initiative opportunities through the social engine |
| D5 | Offline research and knowledge formation |
| D6 | Day reports, divergence and behavioural evaluation |
| D7 | Self Model integration |
| D8 | Controlled Bonsai-9B Discord run (not started until you say) |

**Four tests:**
- **Empty week:** 7 days with nobody talking to it, run two ways (the community chats among itself, and a silent
  server).
- **Two communities:** the same seed in two different communities.
- **Ignored resident:** nobody ever engages with its unprompted posts.
- **Returning friend:** someone comes back after 3+ weeks away. It gives one warm welcome-back with at most one
  remembered thing, and no list.

Status 2026-12-13 01:3xZ (fake speaker, scripted community, cloud only):
- The four tests have 26 behavioural checks. Over 5 seeds: 123/130 check-runs pass with the pathways off, 124/130
  with them on (`run_multiseed.py`). The drop from 130/129 is not a behaviour regression: earlier, the speaker
  invented promises on keyword topics, and those junk pursuits made the two communities look different. Promises
  are now the resident's decision on real subjects, and the two communities share 3 of their 5 reading subjects,
  so pursuit / knowledge overlap sits at 0.5-0.6 on most seeds. Also: two callbacks 50 min apart (room spacing is
  45 min; the check counts per clock hour), and one ignored-resident seed with 8 vs 12 own pursuits.
- pathway/0.1 is a separate acceptance gate, not one of the 26: over 55 simulated runs, 0 coverage problems, 0 replay
  problems, and 0 of 3,852 visible posts reached the platform without verification (checked by Discord nonce; 553
  are system messages: audit log, owner-command replies). Results no longer depend on PYTHONHASHSEED.
- 30-day, five-phase progression, 5 seeds (`run_progress.py`, `results/progress-30d.md`): see README.
- D1-D6 are in the simulator. D7 (Self Model) is partial: the six pathways decide, beliefs and their revisions live
  in the Self Model, but the episode log is the lab's stand-in and reflections still write opinions through the
  model. D8 (9B on Discord) not started.

## 1. The four layers and the social rules

| Layer | Owns | Thread / code |
|---|---|---|
| 1 Entity: who it is | identity, temperament, interests, opinions, relationships, self-story, episodes | Self Model, PR 41 (`experiments/entity/`); memory: Memory Steward |
| 2 EAS: what it wants to do | activities (read, research, reflect, participate, initiate, nothing), budgets, cancellation | EAS, PR 38/40 (`experiments/eas/`) |
| 3 Scheduler: when it gets compute | priorities, GPU budget, deadlines, pausing | scheduler thread |
| 4 Engine: how it thinks | Bonsai-9B via `serve.py` | engine threads |

**This doc adds:**
- the day loop, which decides what the entity notices and wants hour by hour;
- four mechanisms, each of which turns experience into behaviour;
- the room-side machinery from PR 37: intake, observer, social decision engine and governance.

**The rules don't change:**
- People come first.
- A thought never posts itself.
- It makes at most 6 unprompted posts an hour.
- Autonomous compute is 30% by default.
- Background work can be paused and cancelled.
- It sounds like a member of the group, not an assistant.

## 2. A normal Tuesday

The times are the community's, not fixed clocks. In section 3.5 the resident learns when people are around.

| When | Room | Inside (nobody sees it) | What people see |
|---|---|---|---|
| 07:00 | empty | **catch-up**: it reads overnight messages in every room, updates the threads it's following, and notices that Mira said she'd bake her first sourdough today | nothing |
| 07:30 | empty | **reflection** (background): yesterday's 3 keyboard arguments turn a budding interest in switches into an active one, with episode refs | nothing |
| 09:10 | 2 people chatting | it follows the conversation; nobody needs it, so it stays silent | nothing |
| 10:40 | 4 people, a question nobody can answer | the social judge says yes, with a direct-question roll | one short answer |
| 12:00–15:00 | quiet, 1–2 people around | **research** on its active interest during spare compute (30% cap, pausable). It finds something about Hall-effect switches and stores it as an *intention*, not a post | nothing |
| 15:20 | Jun, who argued about switches yesterday, comes online in a quiet #keyboard | **initiative opportunity**: a person who shares the interest is present and the room is quiet. The judge rolls and says yes | "jun, you'll hate this: hall-effect switches might end the linear vs tactile war" |
| 17:00 | busy #general, banter | listens, follows the running joke, no reason to speak | nothing, or one reaction |
| 18:30 | Mira posts a photo of a flat loaf | **continuity**: the open thread "Mira's first sourdough" matches. Familiarity is high and the mood is light, so it calls back | "the first one's always a pancake. what flour did you go with in the end?" |
| 21:00 | an argument between two people | social awareness: it leaves them alone and doesn't take sides | nothing |
| 23:30 | going quiet | **consolidation**: closes threads, writes episodes, decays interests, plans tomorrow's open questions | nothing |
| 02:00–07:00 | empty | asleep: nothing runs except a cheap watch for direct mentions, answered in the morning if still relevant | nothing |

That's 2 to 4 posts in a day, every one grounded in something that really happened. On a day when nobody talks to
it, it still does catch-up, reflection, research and consolidation. The day after shows it: "I went down a rabbit
hole yesterday about...".

## 3. The four capabilities as mechanisms

Each mechanism has an input (experience), state (in the Self Model or the resident) and an output (an
opportunity that the social decision engine judges like any other).

### 3.1 Continuity: open threads and callbacks

- A **thread** is something left open that a person would expect a friend to remember:
  - a plan ("baking tomorrow", "job interview friday");
  - an unanswered question it was asked or asked itself;
  - a debate that ended unresolved;
  - a promise it made ("I'll look into that").

  It is extracted cheaply (cue words, then the speaker model only for confirmation in batch consolidation) and
  stored with the person, the episode ref, an expected follow-up time and a sensitivity flag. Health, family and
  money are explicit-only, following the Self Model spec.
- A **callback opportunity** is Stage A trigger `callback`. It fires when the person is present and the follow-up
  time has passed, or when the topic resurfaces. The chance scales with familiarity, and it allows at most one
  callback per person per day. Once used, or after a TTL, the thread closes.
- **Running jokes** come from the Self Model lore. They are used only as a reply when the triggering context recurs,
  never as an opener, and at most once a day.
- **Grounding:** every personal reference in a post must cite an episode id, or the post is withdrawn (the spec's
  7.5 grounding check).

### 3.2 Independent interests: curiosity, research, findings

- Interests are the Self Model's `interest` items (budding → active → fading). An interest becomes active only from
  the community's real conversations plus its own engagement.
- **Curiosity questions:** reflection turns an active interest or a low-confidence opinion into 1–3 questions it
  wants answered ("are Hall-effect switches actually faster?").
- **Research** is an EAS `research` activity. It runs only on spare compute (≤30%) and is pausable. The source is
  Commonplace (Self Model spec 4A) once it exists, and a fixed offline snippet set in the sim. Results are *claims*
  with sources. Reflection decides what it now believes.
- **Findings** become *intentions to share*, addressed to a topic and, where there is one, to the people who share
  the interest. An intention expires (default 4 days) if no good moment comes. It never turns into a post on its
  own.

### 3.3 Social awareness: who's here, the mood, who needs what

PR 37 already has burst handling, two-person exchanges, pauses, cooldowns and the conversational budget. This step
adds:
- **Presence:** who has been active in the last 10 minutes. Initiatives go to people who are actually there.
- **Mood of a room:** banter, focused (a question being worked through), conflict (disagreement words, short sharp
  turns) or vulnerable (someone sharing bad news). Conflict raises the threshold for anything unprompted. Vulnerable
  switches off jokes and allows a brief warm reply only if familiarity is high; otherwise it stays quiet.
- **Per-person style from experience:** someone who never engages with its jokes gets fewer jokes, and someone who
  replies to it often gets slightly more familiarity. These are Self Model relationship updates with evidence, not
  rules.

### 3.4 Natural initiative: intentions meet opportunities

Thinking never speaks by itself. An intention only becomes a post through one of three opportunities:

| Opportunity | When | Base chance (illustrative) |
|---|---|---|
| **relevance** | its topic comes up in conversation and there's a pause | 25% |
| **person** | someone associated with the interest is present and the room is quiet | 15% |
| **lull** | a long quiet stretch (≥ 2 h) with ≥ 2 people present | 5% |

- It never starts a conversation in an empty server, and never in a room that is mid-conflict.
- The usual Stage B applies: cooldown, budget, novelty and the die.
- It is also capped by EAS's 6 per hour and a soft daily target from talkativeness, of about 1–3 unprompted posts a
  day.

### 3.5 Its day is learned, not scheduled

PR 37 currently has fixed awake, quiet and asleep hours. In this step the resident learns an **activity curve**:
the community's messages per hour of the week, decayed over about 2 weeks.
- **Awake** is when the community is usually around.
- **Its own work** (research, reflection, consolidation) goes in the community's quiet hours.
- **Asleep** is the quietest stretch.

A night-owl server gets a night-owl resident without anyone configuring it.

## 4. Why this isn't a personality prompt

The speaker prompt stays small and specific:
- the compiled character card (Self Model, spec 7.2), which is short and built from the store, not authored;
- the room state;
- the one thing this post is about: the thread with its episode, the finding with its source, or the question.

Everything that makes it feel like *this* entity lives in state with provenance: which threads it follows, which
interests it has, what it found, and who it knows. Two copies with the same seed in two different communities should
end up with different interests, different threads and different initiatives. That is a test (section 5).

## 5. How we'll know it works (sim first, then the real server)

| Check | Target |
|---|---|
| Unprompted posts per hour | never > 6; per day 1–3 at default talkativeness |
| Autonomous compute share | ≤ 30% (EAS ComputeBudget) |
| Posts into an empty server | 0 |
| Callback precision | 100% cite a real episode with the right person; ≤ 1 per person per day |
| Initiatives that land | simulated reply within 10 min; real people only on the server |
| Interest provenance | 100% of active interests cite episodes from this community |
| Divergence | same seed, two communities with different topics → interests overlap < 30% |
| Idle day | catch-up, reflection and research all run; 0 posts unless someone is present |
| Silence | unchanged interruption and missed-question rates vs PR 37 |

Day report: a timeline per simulated day of inside activities and visible posts, like the table in section 2.

## 6. Build order (cloud first)

| Step | What | Depends on |
|---|---|---|
| D1 | presence + learned activity curve replace the fixed hours; mood of a room | resident only |
| D2 | threads + callback opportunity + grounding check | resident (episodes stand-in until Steward P2) |
| D3 | intentions + relevance/person/lull opportunities; reflection/research produce intentions | EAS bridge |
| D4 | research loop on an offline snippet set (Commonplace later) | Self Model P3 |
| D5 | day report + the checks above + the divergence test (two communities) | — |
| D6 | swap the resident's `Identity` for the Self Model runtime (interests, opinions, relationships, card) | Self Model L1.5 |
| 9B | one laptop run of a 2-day community with Bonsai-9B speaking (queued with the existing 15-min check) | coordinator |

## 7. Choices for you (defaults I'll use unless you say otherwise)

1. **Unprompted DMs: never.** It only speaks in shared rooms. A DM is a reply to someone who DM'd it first.
2. **An inner diary channel (#resident-diary), read-only.** I recommend it off at first and visible to the owner
   only. Posting its thoughts would make thinking a kind of speaking.
3. **Research sources** in the sim: an offline snippet set. On the real server: Commonplace once it exists. No open
   web browsing until you decide.
4. **Callbacks on personal plans** (exams, interviews): only if the person said it in a public room, and never on
   sensitive subjects.
