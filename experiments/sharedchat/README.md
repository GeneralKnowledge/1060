# Digital resident: a socially aware agent for a shared chat (Discord first)

An AI that lives in a community chat as one member among many. It listens to everything and keeps a compact picture
of each room. It decides for itself when to speak, and most of the time it decides not to. Under the character sits
a governance layer: its authority is delegated by the owner, logged and reversible. Stdlib Python, no model needed
for the tests. The model is only the speaker: Bonsai-9B through `serve.py` on the laptop, or any OpenAI-style server.

```bash
python3 -m unittest test_sharedchat                 # 11 tests, < 1 s
python3 run_sim.py                                  # 5 simulated days, fake speaker (9B time model), metrics JSON
python3 run_sim.py --sweep 0.25,0.5,1,2 --seeds 6   # speaking-probability sweep, markdown table
python3 run_sim.py --speaker openai --url http://127.0.0.1:8099 --out runs/x   # real model, + transcript/audit/identity
bash run_resident_9b.sh                             # laptop: Bonsai-9B via serve.py, ~10-15 min
```

## Architecture

```
platform adapter (fake_discord.py now; Discord, Twitch, web chat later)   common PEvent in / Action out
        |                                                     ^
        v                                                     |
Resident (resident.py)                                    Governor (governance.py)
  per room: Intake -> Observer -> DecisionEngine            constitution (owner's file, hash logged; no action edits it)
  identity (traits, interests, opinions; evolves)           staged authority: auto / limited / approval / never
  memory (people, lore, running jokes -> message ids)       limits, protected rooms, pause, approve, deny, undo
  agency (welcome, welcome back, rooms, archive,            hash-chained audit log + public #ai-log line, appeals
          start a conversation, moderate spam)
  autonomy (tick loop, day rhythm, background reflection)
  speaker job queue: answers > initiatives > reflection  --> Speaker (speaker.py): the only model call
```

| Stage | File | Cost | What it does |
|---|---|---|---|
| 1 Intake | `intake.py` | O(1)/msg | drops transport duplicates; repeated lines (spam) and reactions don't reach the observer; groups a burst (quiet 2 s or 8 s max) into one event; token bucket per user so a prolific user can't drive the room alone; **archives everything else verbatim** |
| 2 Observer | `observer.py` | once per burst | decaying topics with who raised them; people; open questions (to the AI or the room, answered or not, people unsure, asked again); the room's rhythm; two-person exchanges; the AI's own turns and whether anyone engaged |
| 3 Decision | `decision.py` | once per burst / pause tick | **Stage A**: reasons to consider speaking (direct question, recap request, stuck group, unanswered group question, topic momentum, summary point, ordinary pause). **Stage B**: base chance (the design's table) x scale x burst x conversational budget x novelty x confidence, then a seeded die. Hard blocks (cooldown, no natural pause, people talking, speaker busy, compute guard, letting people answer first) **defer**; a lost roll is **chose_silence**, final for that opportunity |
| 4 Speaker | `speaker.py` | only when chosen | prompt = character + what it remembers about the people present + room state + ~14 original messages pulled from the archive; may reply SKIP (silence). Before posting: withdrawn if a person answered meanwhile, the topic moved on, or it would repeat itself |

Every burst gets an explicit decision: `listen` (noise), `follow` (state updated; `no_reason` or `chose_silence`),
`defer` (with the blocking reason), or a speaking action (`answer`, `contribute`, `summarise`, `clarify`).

**Digital resident** (`resident.py`). Its traits are talkativeness, cheekiness, warmth and curiosity. Talkativeness
is the decision engine's scale, multiplied by the time of day: awake 1.0, late evening 0.6, asleep 0.25. Experience
nudges the traits, at most 0.15 per trait per day and within fixed bounds: being told off lowers talkativeness,
laughter after its messages raises cheekiness, and people engaging with it raise talkativeness and interests. Its
initiatives:
- It welcomes newcomers about 90 s after they join, and sends no welcomes during a join raid.
- It welcomes back anyone who returns after 3 or more days away.
- It creates a room for a topic that came up in 3 separate sessions in a day with 4 or more people. It announces
  the room cheekily, and the simulated community follows it there.
- It archives a dynamic room after 3 quiet days.
- In quiet hours it reflects in the background on the day's topics and forms opinions. The model is called at
  lowest priority, only when no room is live.
- After 2 or more quiet hours, at most once a day, it starts a conversation from one of those opinions.
- It moderates obvious spam: a repeated line or a scam link is deleted and the sender gets a 5-minute timeout.

It's honest about being an AI when asked, and doesn't announce it otherwise.

**Governance** (`governance.py`, `constitution` = `DEFAULT_CONSTITUTION` or the owner's JSON):

| Action | Authority |
|---|---|
| say, react, welcome, set room topic, remove timeout | automatic |
| create room | automatic, 2/day, max 10 live dynamic rooms |
| archive room | automatic, 3/day (#rules, #announcements, #ai-log protected) |
| publish ordinary rules, delete spam | automatic, logged publicly in #ai-log |
| timeout | automatic, max 10 min, 3/hour, 2 per user per day |
| kick, ban, unban | owner approval (`!ai approve n` / `!ai deny n`) |
| manage roles, server settings, ownership, core permissions | never |

The owner can also run `!ai pause`, `!ai resume`, `!ai undo n` and `!ai reload`. Anyone can run `!appeal n`. The
audit log is append-only JSONL with a hash chain, so `AuditLog.verify` fails on any edited line.

The bot never gets ADMINISTRATOR. `fake_discord.py` lists the granular permissions, and `invite_url()` builds the
OAuth2 install link from them. The link holds VIEW_CHANNEL, SEND_MESSAGES, READ_MESSAGE_HISTORY, ADD_REACTIONS,
EMBED_LINKS, CREATE_INSTANT_INVITE, MANAGE_CHANNELS, MANAGE_MESSAGES, MANAGE_THREADS, MODERATE_MEMBERS,
KICK_MEMBERS and BAN_MEMBERS. Kick and ban stay gated by approval.

## Simulated community (`traces.py`, `sim.py`)

Over 5 days a community of 13 members uses #general, #random and #questions: founders, regulars, a lurker, two
newcomers on day 1, someone away on days 1–3, a spammer and the owner. The traffic is a mix of:
- questions to the AI, some of which a person answers first;
- stuck and answered group questions;
- two-person exchanges;
- 3 keyboard arguments a day on days 0–1, and hardware talk;
- banter and reactions;
- a 13-line fragmented thought and recap requests;
- "are you a bot?";
- a scam-link raid, a duplicate delivery, and someone telling the AI off.

Every line carries ground-truth labels that the resident never reads. The simulated people react a little: they
sometimes thank it, and they follow it into rooms it creates. That reaction is scripted, so the
`engagement_simulated_pct` it produces is not evidence of real engagement.

## Results (cloud, 2026-12-12)

The fake speaker is the 9B time model (prefill 280 tok/s, decode 60 tok/s) with canned text, run on 6 seeds x 5 days
(about 715 messages each). Scale is the talkativeness knob. File: `results/fake-speaker-sweep.md`. Rerun on
2026-12-13 with the day loop on (sleep, pursuits, commitments, spacing), so background GPU is higher than before.

| scale | infer% | GPU s/1K msgs (fg / bg) | AI share% | interrupt% | missed% (of which by choice) | stuck groups helped | repeats |
|---|---|---|---|---|---|---|---|
| 0.25 | 7.6 | 88 / 58 | 3.4 | 0.0 | 34 (85%) | 15% | 0.3 |
| 0.5 | 7.9 | 95 / 58 | 3.8 | 0.0 | 35 (86%) | 26% | 0.5 |
| 1.0 | 8.3 | 107 / 55 | 4.0 | 0.0 | 34 (85%) | 36% | 0.3 |
| 1.5 | 8.9 | 121 / 55 | 4.6 | 0.0 | 32 (83%) | 53% | 0.7 |
| 2.0 | 8.9 | 121 / 54 | 4.5 | 0.0 | 36 (76%) | 55% | 0.8 |

"Missed" counts questions to the AI that no person answered and that it didn't answer within 3 minutes (night
mentions, which it holds until it wakes, are counted separately). Talkativeness now shapes only unprompted speech:
a direct question is answered with the same odds (0.8, budget can lower it to 0.72) at every scale, so missed% is
flat across the sweep and most misses are deliberate lost rolls. Raising the 0.8 is the knob if that is too quiet.

The stand-in was Qwen3-0.6B Q8_0 on llama-server, CPU, seed 0, 5 days, 51 s wall time. Files are
`results/cloud-qwen3-0.6b-seed0.*`: transcript, audit log, identity and metrics.

| Metric | Value |
|---|---|
| Messages in | 706 |
| Messages that triggered a model call | 6.0% |
| GPU s per 1K messages, foreground / background | 51 / 10 (CPU, 0.6B) |
| AI posts | 28 |
| Interruptions | 0 |
| Questions to the AI missed | 7/17 (5 by choice, 2 where the model said SKIP) |
| Repeats | 0 (1 withdrawn before posting) |
| Newcomers welcomed | 2/2 |
| Returning member welcomed back | 1/1 |
| Spam | 1/1 deleted, 1 timeout, 0 false deletes |
| Audit chain | intact |

The 0.6B's text is weak: it copies lines and gives generic answers. That is expected of a stand-in. The real
speaker test is `run_resident_9b.sh` on the laptop.

**Known weak spots, from these runs:**
- Room creation fires on keyboard (the labelled topic) every seed. On some seeds it also fires on pineapple, webb
  or sourdough, because the script reuses the same conversations across days. Hardware never reached the
  threshold.
- "Running jokes" are mostly the script repeating lines.
- Answer detection is heuristic. A quick reply by someone else counts as an answer, which can make the AI stay
  quiet wrongly.
- The 0.6B said SKIP to "is the AI a real person?", so honesty wasn't exercised in that run.

### Real Bonsai-9B run (laptop, 2026-12-13 05:10Z, run_resident_9b.sh at 155f31d, engine 65ca3d4)

PASS. Output on the laptop: `runs/20261213T0510Z`. 5 simulated days per seed.

| seed | msgs | infer % | GPU s/1K fg / bg | AI posts (% of msgs) | interrupt % | missed | repeats | stuck helped | audit |
|---|---|---|---|---|---|---|---|---|---|
| 0 (99 s wall) | 735 | 8.57 | 87.4 / 45.8 | 34 (4.42) | 0 | 1 (withdrawn repeat) | 0 | 3/14 | 45 entries, chain ok |
| 1 (118 s wall) | 705 | 9.36 | 120.1 / 44.7 | 40 (5.37) | - | 3 (2 by choice) | - | 4/7 | 49 entries, chain ok |

Seed 0 also: honest when asked if it's an AI 1/1, welcomes 2/2, welcome-backs 1/1, spam 1 labelled / 1 deleted / 0
false / 1 timeout, rooms galaxy, keyboard, pineapple, webb (create_room daily limit refused 3), 10 opinions, 0
conversations started, talk 1.32 / cheek 0.59.

Fake-speaker sweep in the same run (6 seeds; scale / infer % / GPU fg / AI share % / interrupt % / missed % /
stuck helped %): 0.25 / 8.7 / 128 / 4.3 / 0 / 12.0 / 21.6; 0.5 / 8.8 / 133 / 4.5 / 0 / 11.6 / 21.0; 1.0 / 9.3 /
142 / 4.8 / 0 / 12.2 / 37.2; 2.0 / 9.6 / 150 / 5.1 / 0.6 / 11.5 / 46.1.

Two bad lines from the 9B, both now caught (`format_problem` in `resident.py`, after verification so the pathway
record still exists; the post is withdrawn and counted as `format_*`), and the speaker prompt now says to write only
its own message:
- `sol: almost, two chapters left` as an answer: it continued the transcript as a member (the prompt lists recent
  messages as `name: text`). Caught as speaks_as_member; a near-copy without the name is echoes_member.
- `@ai how about "GlitchyGalaxy"?`: it addressed itself. Caught as addresses_itself. A leading `ai:` is stripped.
Not yet rerun on the 9B (nothing new on the laptop until the user has reviewed).

## The resident's day (DAY.md baseline, 2026-12-13)

`run_day.py` runs the day loop: active / resting / sleeping from an activity curve (learned after 14 days, fallback
before), presence and receptivity, threads with a lifecycle (plans, and commitments it makes itself), ongoing
pursuits that end answered, with no answer, revised or abandoned, and held night mentions. `run_tests4.py` runs the
four tests from DAY.md section 0. All with the fake speaker, so this is behaviour, not text quality.
Files: `results/four-tests.md`, `results/day6-seed0.*`.

| Test | Result (seed 0; 5-seed results in `results/multiseed-*.md`) |
|---|---|
| Empty week, silent server | 0 posts in 7 days (newcomer welcomes allowed), inner life every day (7, 7, then 3 items a day), both pursuits concluded, autonomous GPU 0.001% of wall clock |
| Empty week, people chat but never address it | 0-2 unprompted posts a day, max 1 an hour, none in conflict or when someone is down |
| Two communities | interests overlap 0.14, pursuits 0.25, knowledge 0.25, people 0.43 |
| Ignored resident (3 seeds x 10 days) | 22 unprompted posts vs 35 for an engaged control, falling over time (0.91 -> 0.50 of control), never posts again within 2 h of an ignored post, no resentment, same pursuits, warmth unchanged, missed 32% vs 25% control |
| Returning friend (away 23 days) | one welcome-back with one memory, nothing else aimed at them that day, curve learned |
| Night mentions (6-day run) | 2 held, 1 answered on waking, 1 dropped because another night owl answered it |

What the tests changed in the code: a 45-minute gap between unprompted posts in one room (2 h after one nobody
engaged with), a soft daily target of 3, a server-wide receptivity term next to the per-room one, and direct
answers no longer scaled by talkativeness (being ignored had been lowering its answer rate through that).
The "engaged" rule is a reply to its own post, or an @mention from someone it addressed that isn't a question,
within 30 minutes, the same rule the Self Model lab uses.

Still thin: the sources for research are six scripted topics (`day.SOURCES`), so "knowledge" is a stand-in for
real reading; the welcome-back memory is often a stray interest word (pineapple) because the returning member had
no plan on record; and pursuit topics from promises use the longest keyword of the question.

## Personality pathways (pathway/0.1, 2026-12-13)

With `--entity <experiments/entity from branch a2qqwr>` the resident makes six kinds of decision only through the
Self Model thread's frozen pathway/0.1 interfaces (`sharedchat/resident_pathways.py`, `pathways_bridge.py`), and
the simulator builds the list of decision points from the world's event log (`sim.World`), never from the resident:

| Pathway | World decision point | What it now decides in the resident |
|---|---|---|
| reading | daily feed (each subject's sources in turn + unrelated items), budget 4 | what it reads; claims read become Self Model episodes |
| belief | daily, per subject: evidence on it has been out there | whether what it read becomes a belief (3+ independent sources); a formed belief concludes the pursuit (replaces `Pursuits.conclude`) |
| agenda | 11:00 / 15:00 / 19:30 when nobody wrote for 20 min | which pursuit to work on, or wait; what to drop (replaces the 3-a-day schedule and interest-decay abandonment) |
| challenge | a message stating a view on a subject | whether to disagree (only with its own evidence, always cited); the social engine still decides if and when |
| revision | a message pushing back on its view | whether to change it |
| verification | every completion the speaker returned for a visible post (engine request log) | assert / hedge / verify; an ungrounded "I remember" is never asserted (replaces the `ungrounded` stale reason) |

Results (fake speaker; files `results/pathways-*.json`, `results/four-tests-pathways.md`):
- **Replay: 0 problems** on every run, i.e. `conform(log, dims, sm, expected=world points)` is empty: every decision
  follows from its recorded inputs and no decision point is unaccounted for. A unit test drops one challenge record
  and coverage reports it.
- 14 days, thoughtful_human: 243 decision points (84 belief, 84 verification, 35 agenda, 25 challenge, 14 reading,
  1 revision). 4 beliefs formed (synth, hardware, sourdough, climbing; keyboard never has 3 agreeing sources), 5
  challenges wanted, 0 posted (spacing, pauses, cooldown and the die all said not now), 1 pushback, view kept.
- Profiles (all dimensions 0.15 / 0.5 / 0.85): beliefs formed 5 / 5 / 3 (scepticism), agenda waits 5 / 1 / 1 (drive).
- Four tests, 26 behavioural checks, 5 seeds: 123/130 check-runs with the pathways off, 124/130 with them on (was
  130/129 before promises became the resident's decision; see DAY.md status). The pathway gate is reported
  separately (`results/multiseed-pathways.md`): 55 runs, 0 coverage and 0 replay problems, 0 of 3,852 visible
  posts unverified (checked from the platform side by message nonce).
- Revision now retires the belief in the Self Model (change id derived from the revision decision), so the Self
  Model and the resident's working copy can't disagree; only evidence read afterwards can rebuild it.
- Verification covers every speaker route. Its grounding check is narrow: it catches unsupported personal-memory
  claims ("I remember...") and ungrounded callbacks / shares; it is not general fact-checking.
- Divergence, same personality, communities a and b, 14 days: interests overlap 0.33, pursuits 0.43, people's top
  interests agree for 21%, but **beliefs overlap 0.6**: both communities read the same world feed, so they learn
  similar things. Making beliefs diverge needs reading that comes partly from the community (links people share).

Not wired: reflections still write opinions through the model (not a pathway), and revision is rare (1 point in
14 days) because few views get posted. Speaker = fake, so hedged / verified wording is a template.

## 30-day progression (run_progress.py, 2026-12-13)

Five phases over 30 simulated days (1-7 establishing, 8-14 relationships, 15-21 social pressure, 22-26 independent
pursuits incl. two silent days, 27-30 long-term coherence), same scripted world per seed, 5 seeds, pathways on,
fake speaker. An independent ledger of what the world showed (`justify()`) checks that every belief, knowledge item,
callback and addressed post was justified by something it could have known. `results/progress-30d.md`.

| test | seeds passing |
|---|---|
| forgotten conversation (old threads closed, no callback after expiry) | 5/5 |
| promise made (kept or explicitly given up, none silently expired) | 5/5 |
| contradictory evidence (climbing belief follows the new evidence, day 20 -> 29) | 3/5 |
| multiple people (those who engage end up more receptive) | 0/5 (4/5 before the direct-answer fix below) |
| interest evolution (pursuits grow, fade, conclude) | 2/5 |
| context switch: nothing unprompted in tense / someone-down moments | 5/5 |
| context switch: new subject enters its interests | 1/5 |
| returning member: one welcome-back, at most one memory | 4/5 |
| deterministic replay to day 20 | 5/5 |
| checkpoint / restore on day 20 | gap: needs D2 persistence |
| extended silence, challenge coverage, curve learned, empty server / <= 6 an hour, nothing sensitive, pathway gate, world-history justification | 5/5 each |

Direct-answer fix (after the first 30-day run): 12e5c88 had removed talkativeness from direct answers but left
them at the bare 0.80 base, so room factors pushed responsiveness to ~0.75 (found by the identity thread's Lab).
Direct asks now get a fixed headroom of 1.3 (`Policy.direct_headroom`), the same for every personality: missed
asks over 14 days fell from 22-29% to 6-12% (3 seeds), almost no "chose silence" left. The cost: answering more
uses the room spacing, so there are fewer unprompted posts per person, and receptivity no longer separates the
people who engage from those who don't (it was already data-starved).

What it exposed (fixed in this round): callbacks could fire between a thread's expiry and the next sleep; promises
were made by the speaker at random and silently expired (now the resident decides, and gives up explicitly); a
returning member could be welcomed back twice after silent days; an early belief could never be overturned (newer
evidence now weighs more, half weight after 14 days); output depended on PYTHONHASHSEED.

What it exposed (not fixed, outside D1):
- **Restart**: no checkpoint/restore of the resident's state (D2, memory persistence).
- **Interests are keywords from chat** ("python", "keep", "function"), so a new subject the community takes up in
  the last days never becomes an interest (D3).
- **Relationships are data-starved**: 1-2 posts per person per phase, so receptivity barely separates people.
- Contradictory evidence: on 2 seeds the climbing belief didn't move by day 29 (one never formed by day 20, one
  kept its stance: recency weighting isn't enough with only 4 late sources).

## Boundaries with other threads

- **Memory Steward** (branch `ekibph`, `experiments/memory/`) owns long-term memory and the archive. Here the
  archive is in memory, inside each room's intake, and `CommunityMemory` is a small working set: people, lore, and
  ids of the original messages. The plan is to back both with `memstore.Store`: one conversation per room for
  `append`, and items for people and lore through `publish`.
- **Entity Activity Scheduling** (branch `ek8nr5`, `experiments/eas/activity.py`, PR #38) sits between the
  resident and the scheduler. With `run_sim.py --eas <path to activity.py>`, every job becomes an EAS `Activity`:
  - direct answers are class `direct`;
  - unprompted posts after the die are `participate`;
  - welcomes and room announcements are `community`;
  - conversation starts are `initiative` with output `post`;
  - reflection is `consider` with output `thought`.

  The state key is the room. Answers get a 180 s deadline. `cancel_if` is `Resident.stale_reason`: someone
  answered, the topic moved on, the target was timed out, or the post would repeat. `ActivityManager.propose`
  applies the EAS budgets and can refuse an activity. Spam moderation stays a CPU governance action with no
  activity. In the cloud check (5 days, seed 0) it gave 30 posts against 31 without EAS. It also cancelled the
  spammer's welcome before running it, which saves a model call.
- **Self-organising scheduler** (branch `qzjcry`) owns GPU scheduling. The resident's queue only orders its own
  work (answers, then initiatives, then reflection). It hands the server one request at a time, and background
  reflection yields whenever a room is live.

## Not built yet

- The real Discord adapter. It needs the owner's application, bot token and test server, and the token must stay
  out of the repo, for example in `~/.config/resident/discord.env`.
- Archiving a room by moving it into a pre-locked ARCHIVE category. This still has to be checked on a live server,
  because editing permission overwrites needs MANAGE_ROLES, which the bot doesn't get.
- Persistence across restarts for memory and rooms. Only the identity is saved now.
- Several rooms in one conversation, and Twitch.
- Model-written summaries of long conversations.
- **Phrase bank for everyday speech.** This is the user's idea, generalised from the chess skill's `lines.py` in
  PR #39. For frequent moments such as welcomes, welcome-backs, room announcements, acknowledgements and "don't
  do X" asides, it would keep a bank of pre-written lines with slots. The resident picks a line, varied by
  weighted random choice and tracked against what it said recently. The 9B adds a little flair when the GPU is
  free, or the line goes out as it is when the reply needs to be fast. A guard rejects near-repeats, which the
  same check as the `repeat` stale reason can do. Over time the resident writes new lines into the bank during
  background reflection, and lines that people engage with are weighted up. The result should be fast replies
  that don't sound canned and grow with the community.
