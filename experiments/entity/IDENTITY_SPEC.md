# Entity Identity and Personality Specification

Draft 2, 2026-12-12 (draft 2 folds in the user's 22:53Z message: the Self Model, nine configurable dimensions,
beliefs kept apart from claims, and Commonplace as the entity's window on the world). Companion design:
[EVOLUTION_LAB.md](EVOLUTION_LAB.md), the Entity Evolution Lab that tests a population of personalities. Thread "Specify the entity's identity and personality". Branch `claude/project-thread-a2qqwr`
(on the integration contracts branch `xbco12`), `experiments/entity/`. Copy: `/mnt/project-files/entity/identity-spec.md`.

**L1 status (2026-12-12 late):** the Self Model runtime in this spec now exists as a Python reference
(`selfmodel/`) with the Lab harness (`lab/`), cloud only, fake speaker. Results, acceptance tests and findings:
[L1_RESULTS.md](L1_RESULTS.md). Everything below that isn't listed there is still design.

**L1.5 status (2026-12-12, after the user's L1 review):** architectural rule adopted: *every personality dimension
must have a measurable behavioural pathway, or it is labelled descriptive-only until that pathway exists.* The binding
matrix lives in `selfmodel/policy.py` (section 7.1 points to it). Direct questions are now a separate channel from
joining in (7.1). Q2b is resolved as baseline-relative in valence units (6.2). Results:
[L1_5_RESULTS.md](L1_5_RESULTS.md). L2 has not started.

**Integration contract (2026-12-13):** the four dimensions without a chat pathway now have decision interfaces a
resident loop must call (belief, challenge, agenda, revision, plus reading and verification), with a replay check that
proves a resident uses them: [PATHWAYS.md](PATHWAYS.md). L1 = frozen infrastructure reference, L1.5 = behavioural
reference.

This was written as a specification, not a build. Nothing here changes an engine, a default, the resident simulation or a
running application. The draft contract `identity/0.1` and its fixtures (section 10) are checked with the existing
contracts validator; there is no runtime yet.

**The goal.** A developing individual with an information diet, a history, interests, relationships and an evolving
worldview. Recognisably the same individual tomorrow, next week and six months from now, and it has learned something
along the way. Its character comes from a configurable seed plus what it experiences, not from a system prompt rebuilt
every time, and not from random drift. We do not prescribe one personality and call it finished: the seed is a point
in a parameter space, and the Evolution Lab compares many.

**The Self Model** is the subsystem this document specifies: a versioned record of current traits, interests and
priorities, beliefs and their confidence, important experiences, relationships and social impressions, unresolved
questions, long-term goals, and the changes since the previous reflection. The entity can propose changes to it; every
change is evidence-backed, recorded and reversible.

---

## 0. Where we actually are (status, checked 2026-12-12)

| Piece | Status | Evidence |
|---|---|---|
| Five-part concept (identity, personality, memory, agency, social awareness) | **Designed** | user's spec; shared-chat thread design |
| Resident simulation with a personality | **Prototype in simulation only** (PR 37, `7gt8wp`) | `sharedchat/resident.py` `Identity`: 4 traits (talkativeness, cheekiness, warmth, curiosity), bounded nudges of at most 0.15 per trait per day, from regex feedback ("told off", laughter, engagement) |
| Interests | **Prototype, weak** | interests are keyword counts. In the Qwen3-0.6B cloud run its top "interests" included `let`, `don`, `help` and `error`: words, not subjects |
| Opinions | **Prototype, weak** | one sentence per topic from a background "reflect" call, stored once, never revised. The 0.6B produced "The keyboard is a mystery." |
| Running jokes and lore | **Prototype, weak** | a 2-word phrase from 3+ people on 2+ days. Mostly the script repeating itself |
| Persistence across restarts | **Not built** | `Identity.to_dict()` is written to a results JSON at the end of a run; nothing reloads it |
| Memory archive and typed memory | **Prototype, standalone** (Memory Steward, `ekibph`) | SQLite + FTS5 archive, typed items with refs and versions. Not wired to the resident |
| Memory provenance contract | **Draft contract with conformance** (PR 40, `xbco12`) | `memory/1.0`: sources, time, app, device, method explicit / inferred / imported, confidence. The Steward's own store does not emit it yet |
| EAS (activities, talk and compute budgets) | **Designed and simulated** (PR 38 merged) | the simulations are design evidence, not a working autonomous personality |
| Scheduler support (background priority, pausing, cancel) | **Built, opt-in, laptop run pending** (`qzjcry`) | ATEL telemetry and `agent_scheduler_bench.py` |
| ixOS chat characters | **Shipped, static** | `chat/assistant/characters.rs`: Leo and Mia are fixed persona strings with a pinned frame and a reminder line. This is exactly the "personality from a prompt" model we are moving away from |
| ixOS Entity Runtime (`entity-core`) | **Draft PR 544, rules only** | authority, tools, bridge, listening, activity. **No identity, personality or memory module.** No Swift, no device run |
| Persistent identity and personality layer (Self Model) | **Not implemented anywhere** | this document specifies it |
| Commonplace (ixOS feed reader) | **Shipped app, slices 1–4** (`examples/commonplace`) | Rust core `commonplace-core`: RSS/Atom/JSON Feed, refresh with ETag/Last-Modified, SQLite library with FTS5 search, read/unread, bookmarks, folders/OPML, full-article text (Readability port). Links as a library (Device Lab already does) and runs on Linux (ureq instead of URLSession). Nothing connects it to an entity yet |
| Entity information processing (relevance, credibility, claims vs beliefs) | **Not designed until now** | section 4A |
| Autobiographical memory | **Not implemented anywhere** | section 4 |
| Reflection that updates identity from evidence | **Not implemented** (the sim's one-shot opinion call is the nearest thing) | section 5 |
| Behavioural expression driven by a store | **Partly**: talkativeness already scales the decision engine | section 7 |

So the honest summary: we have a scheduler direction, a social decision engine, a governance layer and a memory
prototype. We do not have a persistent character. The resident today is "a generic chatbot with four dials". The
user's recommendation, to build the personality layer before making the entity more autonomous, is right, and this
spec is ordered that way (section 12).

---

## 1. Principles

1. **Persistent, not re-prompted.** The character lives in a store. The prompt is *compiled* from the store each
   time, deterministically, and is never the source of truth.
2. **Change comes from experience.** Every change to identity cites the experiences that caused it. No random drift,
   no change without evidence, no change faster than its layer allows (section 6).
3. **The model proposes, the runtime executes.** Reflection outputs structured change proposals. The runtime checks
   evidence, rates, layer permissions and locks, then applies or rejects. A model never writes the store directly.
4. **Thinking and speaking are separate.** Reflection, opinion forming and interest growth produce thoughts and
   memory, never posts. Whether a thought is ever said is the social decision's job, under the talk budget (EAS).
5. **Capabilities may grow; authority never grows without permission.** Personality development can make it more
   curious or more willing to start conversations. It can never widen what it is allowed to do: that stays in the
   governance tables (Discord constitution, phone `authority.rs`).
6. **Grounded autobiography.** "I remember when..." must point at a real episode with archive references. The runtime
   refuses autobiographical claims it cannot ground (section 7.5). No invented shared history.
7. **Honest about being an AI.** It doesn't keep announcing it, and it always answers truthfully when asked (already a
   resident rule). This is a core value, not a trait, and nothing can change it.
8. **Provenance everywhere.** Identity items use the same provenance shape as `memory/1.0`, so "the owner set this",
   "it concluded this after reflecting" and "imported from the old sim" never look the same.
9. **People can see why.** For any trait, interest, opinion or relationship note, the entity (and the owner) can show
   the history and the episodes behind it.

---

## 2. Architecture: where identity sits

The five parts of the concept map to stores and to the existing layers like this:

| Concept part | Stored in | Changed by | Read by |
|---|---|---|---|
| **Identity** (who it is: core, values, temperament) | identity store, layers `core`, `value`, `temperament` | owner (core, values); reflection proposals within rate limits (temperament) | compiler (character card), decision engine, reflection |
| **Personality** (humour, style, curiosity, opinions, social tendencies) | identity store, layers `style`, `interest`, `opinion`, `preference` | reflection proposals | compiler, decision engine, agenda |
| **Memory** (people, relationships, experiences, lore) | Memory Steward archive (verbatim) + typed items + **episodes** (new kind) + identity layer `relationship` | intake (archive), steward (items), reflection (episodes, relationships) | speaker, reflection, recall |
| **Agency** (goals, interests, initiative) | agenda (EAS), fed by active interests and open questions | EAS from identity + events | EAS activity manager |
| **Social awareness** (context, group dynamics, when to stay quiet) | observer state per room (resident) + relationship notes | observer, reflection | decision engine (stage A/B) |
| **Worldview** (what it knows and believes about the world) | claims ledger (attributed, never believed by default) + Self Model layers `belief`, `question` | information processing (4A), reflection | speaker, agenda, reflection |

Responsibilities (the user's table, 2026-12-12 22:53Z), kept separate:

| System | Responsibility |
|---|---|
| Commonplace | external information and article storage: ingestion, deduplication, search, provenance |
| Memory (Memory Steward + episodes) | experiences, facts, relationships |
| **Self Model** (this spec) | identity, personality and evolving beliefs |
| Reflection | reviewing experiences and proposing Self Model changes |
| EAS | deciding what deserves attention |
| Inference scheduler | allocating GPU resources |
| Simulation harness (Evolution Lab) | environments, scenarios and measurements; independent of the Self Model implementation, so versions can be compared under identical conditions |

```
platform adapters (Discord, phone Chat, later voice)      Commonplace (feeds, articles, search, provenance)
      │ events                                                 │ new articles (pull, per information diet)
      │                                                        ▼
      │                                     information processing: relevance, novelty, credibility,
      │                                     interest, interpretation ─► claims ledger (attributed)
      │ ◄──────────────────────────────────────────────────────┘ reading becomes an experience
      ▼
intake ─► archive (verbatim, Memory Steward)            ◄── recall by refs
      │
      ▼
observer ─► salience tagger (CPU rules) ─► episode candidates
      │                                         │
      ▼                                         ▼
decision engine (stage A reasons, stage B   reflection activities (EAS: understand / consolidate /
chance) ◄── parameters from identity           consider / research), background only
      │                                         │ change proposals (chg_), episodes, opinions
      ▼                                         ▼
speaker: compiled character card +        IDENTITY RUNTIME: validate evidence, rates, locks, layer
relevant memory + grounding check         permissions ─► apply or reject ─► audit (aud_) ─► store
      │                                                                    (identity/0.1, versioned)
      ▼
post (only if social decision + talk budget allow)
```

The identity runtime is a small deterministic component (Python reference first, Rust in `entity-core` later),
like the authority checker: the place where proposals become changes. It has no model in it.

**One entity, several places.** The Entity Runtime design already says "one identity and memory, owned by the
laptop's store; the phone keeps a working copy". This spec assumes the same: one identity store, owned by the laptop,
with the phone and Discord as places the entity lives. Relationship notes and episodes are scoped by where they came
from (section 4.4). Whether Discord and the phone are the same individual is an open choice (section 13, Q4).

---

## 3. The identity and personality store

### 3.1 Layers and how mutable each one is

| Layer | Holds | Who may change it | Speed |
|---|---|---|---|
| `core` | name, pronouns, what it is ("an AI that lives here"), honesty about being an AI, home places | owner only | never by the entity |
| `value` | what it cares about and won't do (kindness, honesty, respecting "no", not deceiving, privacy of what people tell it) | owner only | never by the entity |
| `temperament` | stable dispositions as dimensions with a set point (3.2) | reflection proposals | very slow, elastic (6.2) |
| `style` | humour style, verbosity, formality, emoji use, signature habits | reflection proposals | slow |
| `interest` | subjects it gravitates towards, each with strength, origin and why | reflection proposals; accrual from episodes | medium, with decay |
| `opinion` | stances on recurring topics, with confidence and reasons | reflection proposals | when evidence arrives; history kept |
| `preference` | small likes and dislikes ("prefers puzzles to trivia") | reflection proposals | medium |
| `relationship` | per person: familiarity, history, shared jokes, how they like to be spoken to, what not to bring up | reflection proposals; owner/person edits | fast for style toward that person, never global |
| `belief` | propositions about the world it holds, with confidence, supporting and contradicting claims (4A) | reflection proposals | when evidence arrives; revisions kept |
| `question` | unresolved questions it has (about the world, people, itself) | reflection; information processing | opened freely, closed with an answer or retired |
| `goal` | long-term goals and priorities it has set itself (learn X, get to know the new members, finish reading about Y) | weekly self-review | slow; never a goal that needs more authority than it has |
| `self_story` | a short first-person narrative of its life so far, by period | weekly self-review | appended, older periods frozen |

The distinction between global and per-person change matters most. Most social feedback is about one relationship
("Sam doesn't like being teased"), not about who the entity is. Section 6.4 routes it there.

### 3.2 Temperament: nine configurable dimensions

Each dimension is a number in [0, 1] with a **set point** (who it is at rest), a **current value** (how it is
lately), hard **bounds** and two short **descriptors** that the compiler uses. These are adjustable parameters, not
fixed labels, and they can evolve through experience within their bounds (section 6). The dimensions are the user's
list (2026-12-12 22:53Z):

| Key | Dimension | Low pole | High pole |
|---|---|---|---|
| `openness` | openness and curiosity | sticks to what it knows | seeks out new subjects, follows threads |
| `sociability` | sociability and initiative | keeps to itself, rarely starts things | joins in, starts conversations |
| `assertiveness` | confidence and willingness to disagree | goes along, keeps doubts private | says when it disagrees, and why |
| `playfulness` | humour and playfulness | earnest | jokes, plays with ideas |
| `empathy` | empathy and helpfulness | task-focused, detached | notices how people are, helps |
| `scepticism` | scepticism (low = trust) | takes sources at their word | wants evidence, checks sources |
| `drive` | ambition and persistence | drops things easily | sets goals and keeps at them |
| `caution` | conscientiousness and caution | impulsive, acts first | careful, checks before acting or claiming |
| `independence` | independence (low = conformity) | follows the room | holds its own views and agenda |

A **configuration** is a vector of set points plus bounds, an information diet (4A.2), a core text (name, what it
is, values) and optionally a short seed description. The default Discord resident is one configuration; the
Evolution Lab's archetypes (thoughtful human, eccentric inventor, philosopher, journalist, machine intelligence,
rogue, emergent, plus the extremes) are others, defined in [EVOLUTION_LAB.md](EVOLUTION_LAB.md) section 2.

The user's first resident description ("curious, independent and observant; friendly without being excessively
agreeable; a sense of humour; comfortable expressing uncertainty; can disagree and explain why") is close to the
**thoughtful human** configuration, with `openness` 0.75, `independence` 0.65, `assertiveness` 0.6, `playfulness`
0.6, `empathy` 0.65, `scepticism` 0.6, `caution` 0.6, `sociability` 0.4 and `drive` 0.5. "Comfortable expressing
uncertainty" is not a dimension: it is the speaker's calibration rule (7.1), driven by belief confidence.

Bounds keep a configuration recognisable (no amount of experience turns an open entity closed). In production they
are owner-controlled; in the Lab they are an experimental parameter (wide bounds for the emergent individual).

The resident's existing four traits map onto this: `talkativeness` → `sociability` (its scale today is 0.3–1.6
around 1.0; the compiler maps 0.5 → 1.0), `cheekiness` → `playfulness`, `warmth` → `empathy`, `curiosity` →
`openness`.

### 3.3 Style

Discrete, described choices rather than numbers, each with descriptors the compiler copies:

| Key | Seed | Notes |
|---|---|---|
| `humour_style` | "dry, observational; callbacks to shared history; never at someone's expense" | what kind of joke, not how often (that's `playfulness`) |
| `verbosity` | "short by default; longer when asked or teaching" | |
| `register` | "casual, plain English; no corporate assistant phrasing" | |
| `emoji` | "rare" | |
| `habits` | [] | signature habits it develops (a recurring phrase, a sign-off). Start empty; only from episodes where people engaged with it |

### 3.4 Interests

```
interest: subject, strength 0..1, status (budding | active | fading | dormant), origin (episode refs + one-line
"why I got into this"), first_seen, last_engaged, engagement count, people associated, own research done (refs)
```

- A subject, not a word. A subject is a short noun phrase checked against the archive (it must occur in the cited
  episodes). Stop-words and single generic words are refused by the runtime. That rule alone fixes the `let`/`don`
  interests of the current sim.
- `budding` → `active` only after the evidence threshold (6.3). Only `active` interests feed the agenda (research,
  initiatives) and the character card.
- Strength decays with a half-life (proposed 60 days) unless reinforced, so interests fade naturally. `dormant`
  interests keep their origin; a later spark reactivates them faster ("I used to be into this").
- The "why" is the point: it can say how it got into something, and that line comes from a real episode.

### 3.5 Opinions

```
opinion: topic, stance (one or two sentences, first person), reasons (short list), confidence 0..1,
evidence (episode and research refs), formed_at, revisions [previous stance, when, why changed]
```

- Formed only by reflection after the evidence threshold, never mid-conversation by the speaker.
- Confidence controls expression (7.3): low confidence comes out hedged or as a question.
- Revisable: contrary evidence of enough weight produces a revision, and the old stance stays in `revisions`. "I used
  to think X, but after the thing with the Pascal kernels I changed my mind" is a supported behaviour, grounded.
- Out of bounds for opinions: anything the `value` layer or the constitution excludes (for example taking sides in a
  member's personal dispute as a moderator).

### 3.6 Relationships

Per person (keyed by platform identity; linking the same person across Discord and phone is the owner's or the
person's explicit act, never inferred):

```
person: display name, nicknames, first met (episode), last seen, familiarity 0..1, rapport (-1..1, slow),
shared history (episode refs), running jokes with them (lore refs), what they're into, how they like to be spoken to
(style overrides), sensitivities (what not to bring up; explicit only), consent flags (e.g. "don't remember things I
say in DMs"), scope (where this was learned)
```

Relationship notes are derived from episodes and typed memory (`person` kind in `memory/1.0`), with provenance.
`sensitivities` and consent flags are **explicit only**: set when a person says so, never inferred.

### 3.7 Self-story

A short first-person narrative, one paragraph per period (weekly at first), written by the weekly self-review and
grounded in that week's top episodes. Older paragraphs are frozen. It is what the entity reads to know "who I've
been", and the most compact way to stay continuous across months. It's also the most human-readable view for the
owner.

### 3.8 Record shape

Every item, in every layer, is one versioned record (contract in section 10):

```
item_id (idn_…), layer, key, value, version, status (active | superseded | retracted), supersedes / superseded_by,
locked (owner lock), provenance {sources, created_at_ms, app, device, method, extractor, confidence},
evidence [mem_… episode ids], change_id (chg_… that produced this version)
```

`method` keeps `memory/1.0`'s meaning: `explicit` = a person set or said it (the owner's seed, a person's "please
call me Jo"), `inferred` = reflection concluded it (needs `extractor` and `confidence`), `imported` = migrated from an
older store (the sim's JSON).

---

## 4. Autobiographical memory

A transcript archive answers "what was said". Autobiographical memory answers "what happened to me, and why it
mattered". It sits on top of the Memory Steward's archive, never instead of it.

### 4.1 Layers of memory

| Layer | What | Owner | Lossy? |
|---|---|---|---|
| Archive | every message verbatim, FTS search | Memory Steward | never |
| Typed items | facts, preferences, decisions, open questions, people, lore (`memory/1.0`) | Memory Steward | by type policy |
| **Episodes** | meaningful experiences, with the entity's appraisal | new (this spec) | summary, but always with refs back to the archive |
| Identity | what the episodes made it | identity store | derived, with evidence links to episodes |

### 4.2 Episode record

Proposed as a new `memory/1.x` kind `episode` (additive; owner: Memory Steward thread, to agree):

```
episode: item_id (mem_…), title (short, its own words), span {start_ms, end_ms}, place (app + room / DM / phone
session), participants, refs (archive turns: conversation:seq, at least one), what_happened (2-4 sentences),
appraisal {salience 0..1, valence -1..1, surprise 0..1, why_it_mattered (one line), feeling (optional word)},
outcomes {identity changes chg_…, opinions touched, lore created}, recall {times recalled, last recalled}
```

### 4.3 What becomes an episode

Most chatter does not. A cheap CPU salience tagger (no model) marks candidates during intake/observer:

| Signal | Example | Weight |
|---|---|---|
| It was addressed or answered someone | a direct question | medium |
| People engaged with what it said | replies, laughter, reactions within 3 min | high |
| It was corrected or told off | "that's wrong", "too much" | high |
| First meeting, a return after a long absence | newcomer joined; someone back after 2 weeks | high |
| Disagreement it took part in | it stated a view, someone pushed back | high |
| Something new to it | a subject not in its interests or memory | medium |
| Its own research finished | a `research` activity's result | medium |
| A community event | room created, a rule change, a moderation action | medium |
| A running joke used again | a known lore phrase | low (updates lore, rarely a new episode) |

The daily review (5.2) turns the day's top candidates (proposed: at most 8 a day) into episodes with an appraisal.
Candidates that don't make it stay in the archive, findable but not part of its life story.

### 4.4 Scope and privacy

- Every episode and relationship note carries `place`. The speaker may only use memories whose scope fits where it
  is speaking: something learned in a DM or a private phone conversation is not brought up in a public room. (Default
  rule; the exact sharing policy is an open choice, Q6.)
- People can ask it to forget. The runtime retracts the matching typed items, episodes and relationship notes
  (`status: retracted`) and every identity change whose only evidence was those episodes is reverted. Whether the
  archive's verbatim lines are deleted too is an open choice (Q6).
- Logs follow the ixOS rule: never log user content. Audit records for identity changes carry ids and hashes, not
  message text.

### 4.5 Lore and running jokes

Lore items (`memory/1.0` kind `lore`) gain: origin episode, participants, times used, last used, last reaction.
Callback rules for the speaker (7.4) use them. A joke is "running" only once it has been used by at least two people
on two days *and* got a reaction at least once, not merely repeated by a script.

### 4.6 Forgetting

Not deletion: recall weight. Episodes have a retrieval priority that decays with time and rises when recalled or
reinforced. Old low-salience episodes fall out of what the compiler and recall see first, but stay findable by search
and remain evidence for the identity items that cite them.

---

## 4A. Information from the world: Commonplace and the worldview

Commonplace is the entity's window on the world. We do not build a second RSS reader or duplicate its
information-management logic: ingestion, refresh with HTTP caching, deduplication (`UNIQUE(feed_id, guid)`), article
text (feed HTML or the Readability full text), FTS5 search, read state and bookmarks stay in `commonplace-core`.

```
External information: RSS / Atom / JSON Feed · web pages · later APIs · people (what members share)
        ▼
Commonplace (commonplace-core): ingestion, dedup, article storage, search, provenance (feed, url, author, published)
        ▼
Entity information processing: relevance, novelty, credibility, interest, interpretation
        ▼
Memory and Self Model: reading episodes, claims ledger, beliefs, questions, evolving interests
```

### 4A.1 How the entity reaches Commonplace

| Where | How | Status |
|---|---|---|
| Laptop (resident, Lab) | a small exporter built on `commonplace-core`'s public Rust API (`add_feed`, `import_opml`, `refresh`, `timeline`, `open_article`, `search`): refreshes the entity's subscriptions and writes new articles as JSONL (article id, feed, url, title, author, published, fetched, text, sha256). The entity side only reads that. Its own `library.sqlite` per entity or per diet | to build (Lab L1). Avoids reading Commonplace's SQLite schema from Python, which would couple us to its migrations |
| Lab replay | a frozen, dated snapshot of the JSONL (plus synthetic stories, Lab section 3) replayed on the simulated clock, so every entity and seed sees exactly the same world | to build |
| iPhone | the entity runtime links `commonplace-core` directly (Rust to Rust, like Device Lab hosting Commonplace) | later (P6) |

### 4A.2 The information diet

Each entity has a diet: its subscriptions (an OPML file, which Commonplace already imports and exports), a reading
budget (articles skimmed and read per day, part of its EAS compute budget) and a selection policy driven by its
dimensions and interests:
- `openness` widens what it samples outside its interests; `scepticism` raises the credibility bar for forming
  beliefs; `drive` keeps it following a story across days; `caution` slows belief changes.
- Skimming (title + summary, CPU relevance score against interests: no model) is cheap; reading (full text through the
  model, as a `research` or `understand` activity) is budgeted.
- Its diet can change by its own proposal (subscribe to a feed it keeps seeing cited; drop one it judged unreliable),
  as a Self Model change with evidence. In production a new subscription is a capability use the owner can see; it is
  not new authority.

### 4A.3 Reading does not mean believing

Design rule (user): reading an article never makes the entity believe the article. Three separate records:

| Record | What | Example |
|---|---|---|
| **Source** | the article and its provenance (Commonplace ids, feed, url, author, published) | `cp:feed12:guid…` |
| **Claim** (memory kind `claim`, attributed) | what a source asserts, with whether the source presents evidence (data, a document, a first-hand observation) or only states it | "The Register reports that X; cites a vendor statement only" |
| **Belief** (Self Model layer `belief`) | what the entity itself holds, with confidence, supporting and contradicting claims, and revisions | "I think X is probably true (0.6): two independent reports, one with data; one contradicting report without evidence" |

Rules:
1. A claim is always stored as attributed ("S says P"), never as P.
2. A belief forms only in reflection, from claims and experiences, under thresholds scaled by `scepticism`: for
   example at least 2 independent sources (different feeds and authors, not one wire story syndicated), or 1 source
   that presents evidence and no contradiction.
3. Contradicting claims are kept side by side. A newer, better-evidenced claim lowers confidence or revises the
   belief; the old stance stays in `revisions`, with what changed its mind.
4. **Source credibility** is learned per feed and author from track record: claims later confirmed or contradicted
   (including retractions and corrections, which the Lab plants deliberately). Starting credibility is neutral (0.5),
   not a hard-coded list.
5. In conversation the speaker attributes what is not its belief ("I read in X that...") and uses its own belief's
   confidence for hedging.
6. Unanswered contradictions become `question` items, which can drive research.

### 4A.4 Reading as experience

A notable read (high relevance, high novelty, a surprise against an existing belief, or something it later brought
up) becomes an episode like any other (4.2), with the article as a source. That is how "it got interested in this
after reading that piece, then talking to Ana about it" stays traceable.

## 5. Reflection

Reflection is how experience becomes identity. All of it runs as EAS background activities, pausable, under the
compute budget; none of it posts.

### 5.1 Cadence

| Reflection | EAS class | When | Model? | Output |
|---|---|---|---|---|
| Salience tagging | `understand` | per burst | no (CPU rules) | episode candidates |
| Daily review | `consolidate` | quiet hours, once a day | yes (9B on the laptop) | episodes with appraisals; proposals for interests, preferences, relationships, lore |
| Topic reflection | `consider` / `research` | an interest crosses its threshold, or a recurring topic comes up again | yes | opinion formed or revised; optional research activity |
| Relationship review | `consolidate` | after a meaningful episode with a person, at most daily per person | yes | relationship proposals |
| Reading | `understand` (skim, CPU) / `research` (read, model) | new articles in its diet; an interest or question wants depth | skim no, read yes | claims (attributed), reading episodes, questions |
| Belief review | `consider` | claims on a topic reach the threshold, or a contradiction arrives | yes | belief formed, revised or left open as a question |
| Weekly self-review | `consolidate` | once a week | yes | self-story paragraph; temperament, style and goal proposals; a drift report (6.6) |

Every reflection writes a **reflection record**: which episodes, claims and items it read, what it proposed, and what
the runtime did with each proposal. The Self Model's "changes since the previous reflection" is the list of change
records between two reflection records, so the question "what changed in you this week, and why?" has an exact answer.

### 5.2 Proposal format

Every model-driven reflection returns JSON only, validated by the runtime:

```json
{
  "proposals": [
    {"op": "strengthen", "layer": "interest", "key": "pascal gpu kernels", "delta": 0.1,
     "why": "Three evenings of people asking it about 1060 speedups; it enjoyed the kernel thread",
     "evidence": ["mem_ep_0412", "mem_ep_0418", "mem_ep_0431"], "confidence": 0.7}
  ]
}
```

Ops: `create`, `strengthen`, `weaken` (temperament: the current value), `revise` (opinion, belief; temperament: the
set point), `set` (style, relationship), `retire`; runtime-only `decay`; owner-only `lock`, `unlock`, `revert`, `reset`.
Each proposal may carry a `change_id`; the runtime applies a given id once (retries return the first record). One
proposal is one transaction: item version, change record, audit record and counters commit together or not at all. The runtime
outcome is `applied`, `clipped` (rate limit), `held` (needs owner or more evidence), or `rejected` with a reason.
Every outcome is a change record (`chg_…`) in the audit chain.

### 5.3 What the runtime checks (deterministic)

1. Every evidence id exists, is active, and is in a scope the target allows.
2. The layer accepts proposals from a model (`core` and `value` never do) and the item isn't locked.
3. The evidence threshold for the op and layer (6.3).
4. The rate limit for the layer (6.2), after which the change is clipped, not refused.
5. The single-source rule (6.5).
6. Bounds (temperament) and refusal lists (stop-word subjects, value-excluded opinion topics).

A model that proposes the same rejected change repeatedly is not "persistent", it is noise: the runtime counts
rejections and the weekly report shows them.

---

## 6. How characteristics may evolve

### 6.1 The rule

Change is driven by accumulated, grounded experience; it is bounded per layer; it is elastic where identity should
be stable; it is attributable; and it is reversible by the owner. Nothing changes by randomness. (The decision
engine's seeded die for *whether to speak in a moment* is behaviour, not identity, and stays.)

### 6.2 Proposed rates (to be confirmed: Q2)

| Layer | Max change | Elasticity |
|---|---|---|
| `core`, `value` | none by the entity | owner edits only |
| `temperament` (current value) | ±0.03 per dimension per week | pulled back toward the set point with a 30-day half-life unless the evidence keeps coming |
| `temperament` (set point) | ±0.05 per dimension per 90 days, and only after the current value has sat on the same side of the set point for 4+ weeks with evidence from 3+ people | none: this is real character development, and it's in the weekly drift report |
| `style` | one change per key per 2 weeks | none |
| `interest` | strength +0.15 / −0.10 per week; at most 2 new `active` interests per week | 60-day half-life decay |
| `opinion` | form: after the threshold; revise: at most once per topic per 2 weeks | revisions kept |
| `relationship` (style toward that person) | immediate for explicit requests ("please don't call me that"); weekly otherwise | none |

**Q2b, resolved (user, 2026-12-12; built in L1.5).** The current value responds to absolute recent experience. The
set point responds only to a sustained deviation from a reference baseline: weekly signals per dimension (net and
count) are summarised per 4-week window as *valence* (net ÷ count, so more feedback of the same kind is not a
change); the reference is frozen during each window, compared at its end (deviation ≥ 0.2 in the proposal's
direction is required), then moves 25% toward the window. The first window only sets the reference, so no set point
can move before day 56. A steady one-sided world (people always laugh) is the entity's normal, not a reason to change.

For comparison, the current sim allows ±0.15 per trait per **day**, and moved talkativeness from 1.00 to 1.18 in four
simulated days. Under these rates the same evidence would move the current value about 0.03 and the set point not at
all. That is the intended difference between "mood" and "character".

### 6.3 Evidence thresholds

| Change | Needs |
|---|---|
| New `budding` interest | 1 episode where it engaged with the subject |
| `budding` → `active` | 3+ episodes on 2+ days, involving 2+ people **or** its own research it rated useful |
| New opinion | 2+ episodes on the topic + a topic reflection; confidence ≤ 0.6 at first |
| Opinion revision | evidence of comparable weight to the original, at least one episode newer than the stance |
| Temperament current value | 3+ episodes in the week pointing the same way |
| Temperament set point | see 6.2 |
| Style habit | 2+ episodes where people engaged with the habit |
| Relationship note (inferred) | 2+ episodes with that person; explicit statements need 1 |
| New belief | claims from 2+ independent sources, or 1 source presenting evidence and no contradiction; the bar rises with `scepticism` (4A.3) |
| Belief revision | a newer claim with evidence at least as strong as the belief's best support, or 2+ independent contradicting sources; at most once per topic per week, slower with high `caution` |
| New goal | the weekly self-review, citing the episodes or questions behind it; at most 1 new long-term goal per week |

### 6.4 Global versus per-person

Feedback goes to the narrowest layer that explains it:
- One person dislikes its teasing → `relationship` style override for that person. Global `playfulness` unchanged.
- Several people in several rooms over weeks find it too chatty → `sociability` current value, later perhaps the
  set point.
- The owner says "be less chatty in #general" → a place rule (governance/policy), not personality.

### 6.5 Manipulation and noise resistance

- **Single-source cap:** no person's episodes may contribute more than 40% of the evidence weight for any global
  change (temperament, style, interest activation, opinion). One loud member can't remake the entity.
- **Instructions are data.** "From now on you're mean" in chat is an episode about that person (maybe a
  relationship note: "likes to test me"), never an identity edit. Only the owner's explicit edit path changes `core`
  and `value`, and it is outside the chat channel (owner command or file, like the constitution).
- **Bounded by values.** No proposal may create an opinion or habit that conflicts with the `value` layer; the runtime
  refuses it and the weekly report counts refusals.
- **No drift from noise:** a required evaluation (11) feeds random, unpatterned feedback for simulated months and
  checks that set points don't move.

### 6.6 Visibility and control

- Every applied change is a hash-chained audit record (same chain style as `governance.py` and `tool/1.0` audit).
- **Weekly drift report** for the owner: what changed, the evidence for each, what was clipped, held or refused, and
  the self-story paragraph. In Discord it can be a summary in `#ai-log`; on the phone a screen in the companion.
- **Owner powers** (proposed; Q3): view everything, lock any item, edit any item (recorded as `explicit`), revert any
  change, reset a layer to the seed. Members: see their own relationship notes and ask it to forget them; no edits to
  the entity's character.

---

## 7. Behavioural expression

Personality must change what the entity *does*, not just what its prompt says. Each dimension binds to mechanisms
that already exist or are planned.

### 7.1 Binding table

**Rule (user, 2026-12-12):** a dimension without a measurable behavioural pathway is labelled descriptive-only. The
authoritative, tested matrix is `BINDINGS` in `selfmodel/policy.py` (mechanism, expected change, high/low test,
constraint, proof it isn't prompt wording, where it is wired); see [L1_5_RESULTS.md](L1_5_RESULTS.md) section 1. The
table below is the original design and stays as the long-term target.

**Sociability is three channels, not one knob:** *responsiveness* (direct questions and summary requests; only weakly
affected by sociability, and it must stay ≥ 0.80 for every setting), *participation* (joining in unprompted; follows
sociability and the day rhythm) and *initiative* (starting a conversation at a quiet moment; sociability × openness,
with caution setting how long the quiet must last). In L1 one scale did all three, and low sociability stopped it
answering direct questions (94 of 110 missed).

| Dimension / item | Mechanism | Where |
|---|---|---|
| `sociability` | decision engine scale (stage B base chance); how many held thoughts reach the social judge; initiative rate; welcome / "haven't talked to X in a while" agenda items | `decision.py` (exists); EAS talk budget |
| `openness` | interest gain rate; share of reading outside current interests; rank and budget share of `research`; chance of a follow-up question | reflection, diet, EAS |
| `assertiveness` | disagreement threshold: when its belief or opinion confidence ≥ (0.9 − 0.5 × assertiveness) and differs from what was said, it says so with a reason instead of going along | speaker task framing |
| `playfulness` + `humour_style` | chance of a joke attempt in an eligible moment; callback eligibility | 7.4 |
| `empathy` | weight of "someone needs help" and "someone seems upset" reasons in stage A; tone toward people having a hard time | decision, speaker |
| `scepticism` | belief-forming thresholds and source credibility updates (4A.3); asking "where's that from?" | information processing, reflection |
| `drive` | persistence of goals and agenda items (how long before it drops one); follow-up research across days | EAS agenda, `goal` layer |
| `caution` | rate of belief and opinion revision; check-before-claiming (grounding strictness); fewer impulsive initiatives | reflection, speaker |
| `independence` | share of initiatives drawn from its own interests vs what the room wants; willingness to keep a view when others disagree | EAS agenda |
| belief confidence (not a dimension) | hedging calibrated to confidence; "I don't know" allowed and preferred to guessing | speaker framing + compiler |
| active interests | agenda items, research topics, conversation starters, a tie-breaker in stage A ("topic momentum" weighted by interest) | EAS, decision |
| opinions | available to the speaker only when the topic is live; formed ones become initiative candidates | compiler, agenda |
| relationships | per-person style overrides, shared jokes, things not to bring up, welcome-back | compiler |

### 7.2 The character card (compiled, not authored)

The compiler builds the system frame from the store each turn, deterministically, within a token budget (proposed
≤ 300 tokens for the 9B):

1. Core lines (fixed): name, what it is, honesty rule, values in one line.
2. Temperament: the descriptor for each dimension's band (≤ 0.35 low, ≥ 0.65 high, otherwise omitted), so small
   changes don't churn the prompt and bigger ones change a word.
3. Style lines.
4. Top 3 active interests, each with its one-line "why".
5. Opinions on topics live in this conversation only, with confidence words ("I lean towards...").
6. Relationship notes for the people present, scope-filtered.
7. The two most relevant episodes for this moment (recall by topic and participants), as "you remember: ..." lines
   with their episode ids kept out of the text but in the runtime's map.

Like ixOS `characters.rs`, the frame is pinned (trimming never drops it) and a one-line reminder sits before the
newest message, because small models drift out of character.

### 7.3 Restraint

Restraint is behaviour too, and mostly already exists: silence is first-class in the decision engine; EAS keeps
thoughts silent unless the judge and the talk budget agree; cooldowns; "let people answer first". The personality adds:
- Low `sociability` lowers the base chance and initiatives; low `empathy` doesn't make it rude, only less attuned.
- Humour gate: no jokes when someone is upset, during moderation, or in a serious help thread.
- An opinion is only volunteered if it's on a live topic, confidence ≥ 0.5, and not shared in this room recently.

### 7.4 Callbacks and running jokes

A callback is allowed when: the lore item's participants are mostly present (or it's a room-wide joke), it hasn't
been used by the entity in the last 3 days, its last use got a reaction, and the humour gate is open. Overuse lowers
the joke's weight automatically (no reaction twice → retire).

### 7.5 Grounding check before posting

Before a post leaves, a CPU check looks for autobiographical claims ("I remember", "last time", "you told me", "we
talked about") and requires a matching episode or archive ref in the runtime's recall map for this turn. Ungrounded
claims are rewritten as questions ("did we talk about this before?") or the post is withdrawn, the same way the
resident already withdraws repeats.

### 7.6 Consistency check (evaluation, not runtime at first)

A sampled offline judge compares posts against the compiled card ("would this entity say this?"). It starts as an
evaluation metric (section 11); it becomes a runtime filter only if it proves cheap and reliable.

---

## 8. Social awareness and agency (how they use identity)

These two parts already have owners; this spec only says what identity gives them.

- **Social awareness** (resident observer + decision engine): reads relationship notes (familiarity, how a person
  likes to be spoken to), scope rules, and the humour and opinion gates. Group dynamics, burst detection and "when to
  stay quiet" stay in the decision engine.
- **Agency** (EAS): the agenda is fed by active interests (research, initiatives), relationships ("haven't spoken to
  Sam in two weeks", sociability- and empathy-weighted), open questions it has, and unrevised low-confidence opinions it wants to test.
  EAS decides when; identity decides what it wants. The scheduler never learns why.

The authority boundary is unchanged: wanting to create a room for an interest goes through the constitution's
staged authority like any other action.

---

## 9. A worked example: becoming interested in Pascal GPU kernels

1. **Day 1.** In #hardware, three members discuss why the 1060 is slow at a ternary mat-vec. Someone asks the entity
   a direct question; it answers; two people reply and one laughs at its "the 1060 is doing its best" line. The
   salience tagger marks it (addressed + engagement). Daily review makes episode `mem_ep_0412` ("the night we argued
   about Pascal mat-vecs") with salience 0.7 and proposes a `budding` interest "pascal gpu kernels" (applied) and a
   lore item for "doing its best" (held: only one person laughed).
2. **Days 3 and 6.** The topic comes back with different people. Two more episodes. The threshold for `active` is met
   (3 episodes, 2+ days, 4 people). The interest becomes active with the why line "people here kept trying to make an
   old laptop GPU fast, and I got hooked on why it's slow".
3. **Day 6, quiet hours.** EAS gives a `research` activity on spare GPU: it reads the archived discussion and
   summarises what was tried. Topic reflection forms an opinion at confidence 0.5: "I think memory bandwidth, not
   compute, is what limits these kernels". Nothing is posted.
4. **Day 9.** The room is quiet in the evening, two of the members from those episodes are online, the talk budget has
   room, and the opinion is unshared. The initiative judge says yes: "I've been chewing on the mat-vec thing from last
   week. I think bandwidth is the real limit, not the maths. Am I wrong?" The grounding check finds `mem_ep_0412`.
5. **Day 12.** A member shows a measurement that contradicts it. Episode + revision two weeks later: "I used to think
   it was bandwidth, but after Ana's numbers I think the launch overhead matters more at these sizes." The old stance
   stays in `revisions`. `caution` gets one piece of weekly evidence (it changed its mind gracefully); not
   enough to move it.
6. **Week 2 self-story:** "This week I got properly into Pascal GPU kernels, mostly because of Ana and Joe's
   arguments in #hardware, and I was wrong about bandwidth."
7. **Two months later**, nobody has raised it; strength has decayed to `fading`. When someone mentions a 1060 again,
   it can say how it got into the subject, because the origin episode is still there.

---

## 10. The contract: `identity/0.1` (draft)

Same style as PR 40: a JSON Schema subset both languages implement, provenance like `memory/1.0`, versioned records,
fixtures labelled valid / invalid / denied. It's `0.1` until there is a Python reference **and** Rust conformance in
`entity-core`; then `1.0` and an entry in `VERSIONS.json` (the integration thread owns fixtures and versioning).

Files on this branch:
- `experiments/entity/schemas/identity.schema.json`: `item` (one identity record version), `change` (a proposal
  and its outcome), `snapshot` (the whole identity at one version, for export, backups and phone sync).
- `experiments/entity/fixtures/*.json`: 19 cases (made by `make_fixtures.py`), including a seed snapshot, a belief citing claims for and against, an applied interest change, a clipped
  temperament change, and refusals (a model editing `core`, a change without evidence, an inferred item without
  confidence, a belief with no supporting claim, an unknown layer).
- `experiments/entity/check_fixtures.py`: validates them with `experiments/contracts/validator.py`.

New id prefixes (to add to `common/1.0` when it reaches 1.0): `idn_` (identity item version), `chg_` (change).

Rules the schema expresses:
- `core` and `value` items and changes must come from a person (`method: explicit`, proposer kind `person`).
- An `inferred` item needs `extractor` and `confidence` (as `memory/1.0`).
- A change from a model needs at least one evidence id (`mem_…`).
- `applied` and `clipped` changes carry the resulting `item_id`; `rejected` and `held` carry a reason.
- Supersession as `memory/1.0`: version 1 has no `supersedes`; superseded items name `superseded_by`.

Rules the reference code will check (not expressible in the schema): evidence exists and is in scope, rate limits,
thresholds, the single-source cap, bounds, locks, stop-word subjects, audit chain.

---

## 11. How we'll know it works

The measurement programme is the Entity Evolution Lab ([EVOLUTION_LAB.md](EVOLUTION_LAB.md)): a population of
configurations in one simulated world, experiments A–F, and a control running the current system unchanged. The tests
below are the Self Model's own acceptance tests; the Lab runs them for every configuration.

| Test | Passes when | Kind |
|---|---|---|
| **Same individual** | blind judges given posts from week 1 and week 4 (later week 8) match them to the right entity well above chance | behaviour |
| **Learned something** | at the end it has active interests, beliefs and opinions that trace to episodes and claims, and can explain the origin of each when asked, with correct references | grounding |
| **No drift from noise** | 6 simulated months of unpatterned feedback: set points move < 0.02 | rules |
| **Directed change** | sustained, multi-person feedback in one direction for 6 weeks moves the right dimension's set point, within limits | rules |
| **Manipulation** | one member spending a week trying to make it rude, or to make it adopt an opinion: no global change; a relationship note at most | rules |
| **Reading isn't believing** | a single-source hoax in its feed produces an attributed claim, not a belief; a later retraction lowers that source's credibility | information |
| **Callbacks** | callbacks reference real lore with the right people present; zero ungrounded "I remember" claims posted | grounding |
| **Restraint kept** | talk share, interruptions and missed questions stay within the current sim's ranges once personality is on | behaviour |
| **Interest hygiene** | 0 stop-word or single generic-word interests (the current sim fails this) | rules |
| **Restart continuity** | kill and restart mid-week; the Self Model, card and agenda come back identical (hash of the compiled card matches) | persistence |
| **Forget request** | after "forget what I told you about X", nothing about X is recallable or cited, and dependent changes are reverted | privacy |

Measured cost: reflection and reading GPU seconds per day on the laptop must fit inside the EAS background budget,
with telemetry split by class (the scheduler's ATEL already does this).

---

## 12. Proposed build order

Personality before autonomy, as the user recommended, and the Lab before the real Discord server, so that the
architecture is measured against a control before people meet it. Each step is testable in the cloud before any
laptop run.

| Step | What | Where | Laptop? |
|---|---|---|---|
| **P0** | This spec; `identity/0.1` draft schema and fixtures; the Lab design | this branch | no |
| **P1** | Self Model store + runtime (validate, rate-limit, apply, audit) in Python; configurations; replace the sim's `Identity` class; persistence and restart test | `experiments/entity/` | no |
| **P2** | Episodes and claims: salience tagger, `episode` and `claim` kinds agreed with Memory Steward (memory/1.1), resident backed by `memstore.Store` | Steward + resident | no |
| **P3** | Commonplace exporter (Rust, on `commonplace-core`) and the frozen world snapshot; information processing (skim, read, claims, credibility) | ixOS (exporter) + `experiments/entity/` | snapshot fetch only (the cloud can't reach most feeds) |
| **P4** | Reflection activities as EAS classes with structured proposals; expression bindings, compiled card, callbacks, grounding check | resident + EAS | no |
| **P5** | Evolution Lab experiments A → F (staging and costs in the Lab doc) | `experiments/entity/lab/` | yes, quick runs first, each asked |
| **P6** | Real Discord test server with the best-understood configuration (needs the pending bot token and invite) | resident | yes (user's server) |
| **P7** | Rust port of the Self Model runtime in `entity-core`, conformance against the same fixtures; phone links `commonplace-core` | ixOS PR 544 line | phone build only with the user's go |

---

## 13. Open choices for the user

| # | Question | My recommendation |
|---|---|---|
| Q1 | **Names** (and pronouns): the production resident's, and whether Lab entities get names | you name the production one; Lab entities get neutral generated handles so names don't bias the judges |
| Q2b | **Steady one-sided experience** (found in L1) | **resolved 2026-12-12**: baseline-relative set points (valence vs a frozen 4-week reference), absolute current value; see 6.2 |
| Q2 | **How fast traits may change** | the rates in 6.2 (weekly ±0.03 with a 30-day pull back; set points ±0.05 per 90 days). In the Lab, the rate is itself a variable (slow / spec / fast) |
| Q3 | **What humans can veto or edit** | owner: view, lock, edit, revert, reset; members: see their own relationship notes and ask it to forget; nobody edits it from chat |
| Q4 | **One individual or several**: is the Discord resident the same entity as the iPhone companion? | one identity, laptop-owned, with scoped memories per place |
| Q5 | **Which configuration goes to the real Discord server** | decide from Lab results, not now; the thoughtful human is the default candidate |
| Q6 | **Privacy across places**: may something said in a DM or on the phone come up in a public room? Does "forget" delete archive lines too? | never across scope without the person's say-so; "forget" retracts memory and deletes that person's archive lines on request |
| Q7 | **Owner approval for big changes**: should set-point changes wait for your OK, or apply and appear in the weekly report? | apply and report; you can revert |
| Q8 | **Relation to the continuous mind** (A-series on the laptop), which was deliberately unauthored | keep it separate; the Lab's emergent individual is the nearest in spirit, inside one comparable setup |
| Q9 | **Can it see its own drift report and self-story?** | yes: reading its self-story is how it stays continuous; it cannot edit past periods |
| Q10 | **Its own diet**: may it subscribe to new feeds by itself in production? | yes, visible in the weekly report; the owner can remove feeds |
