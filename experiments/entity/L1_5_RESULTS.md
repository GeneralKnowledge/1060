# L1.5 Personality Behaviour Discrimination: results (cloud only, fake speaker)

2026-12-12. L1 (35f5288) stays frozen as the reference; L1.5 adds behavioural pathways on top. Everything here runs
in the cloud with the fake speaker (a timing model with canned text) and scripted humans. No real model, no network,
no laptop, no L2. Probabilities in `selfmodel/policy.py` are design choices to tune, not measured human behaviour.

**Short answer.** Every one of the nine dimensions now has a measurable behavioural pathway with a high/low test, a
safety or fairness constraint, and a check that the difference is not prompt wording. Three of them (sociability,
empathy, playfulness) plus caution's initiative timing act inside the running resident. The other five act through
policy decisions the resident's chat loop does not make yet (beliefs, challenges, an agenda, reading, verification).
They are measured by probes on the same functions an entity will call, and the matrix labels them that way.
Personality changes behaviour, not only language: the Lab differences survive an identical character card.

## 1. The rule and the matrix

Rule (user, 2026-12-12): *every personality dimension must have a measurable behavioural pathway, or it must be
labelled as descriptive-only until that pathway exists.* `selfmodel/policy.py` `BINDINGS` is the matrix.
`tests/test_behaviour.py::test_binding_matrix_complete` fails if a dimension or a field is missing, or if a row names
a test that doesn't exist. Style items and the seed description are labelled `DESCRIPTIVE_ONLY` (they change wording only).

| Dimension | Runtime mechanism | Expected change | High vs low test | Constraint (every setting) | Not wording because | Where it acts now |
|---|---|---|---|---|---|---|
| sociability | decision channels: participation scale + initiative rate; responsiveness only weakly | high joins and initiates more; both answer direct questions | `test_sociability_initiative_and_participation`, `test_responsiveness_constraint` | direct-question response ≥ 0.80 for both, within 0.10 | `test_differences_survive_identical_card` | **resident loop** (ChannelEngine, initiatives) |
| openness | share of a fixed reading budget spent on unfamiliar subjects; initiative rate ×0.8–1.2 | high samples more unfamiliar subjects | `test_openness_unfamiliar_sampling` | equal budget; familiar still read | policy decision | probe (reading arrives with L2's news stream); initiative factor in loop |
| assertiveness | challenge threshold when a claim contradicts a held belief | high challenges more | `test_assertiveness_challenges`, `test_challenge_style_interaction` | a challenge always cites belief evidence | policy decision | probe (P4) |
| scepticism | **Self Model runtime** belief rule: support weight needed (weak claim 0.5, with evidence 1.0, one per source) | high forms fewer beliefs from weak sources | `test_scepticism_belief_threshold` | 3+ independent sources with evidence convince every setting | runtime rule | **Self Model runtime** |
| drive | resume an interrupted agenda item at an idle slot; days before abandoning | high completes more | `test_drive_resumes_unfinished_work` | same idle slots | policy decision | probe (P4, EAS agenda) |
| independence | revision under social pressure without new evidence | high keeps its view more | `test_independence_resists_pressure` | with real evidence both revise (≥ 0.8) | policy decision | probe (P4, reflection) |
| empathy | supportive response to distress; tone flag | high supports more | `test_empathy_distress_response`, `test_empathy_and_playfulness_in_runs` | never a joke in distress | tone decided and recorded before generation | **resident loop** (tone flag) + probe |
| playfulness | humour only in eligible moments (banter) | high jokes more where it fits | `test_playfulness_appropriate_humour`, `test_empathy_and_playfulness_in_runs` | 0 humour in distress, moderation, help threads | tone flag | **resident loop** (tone flag) + probe |
| caution | verify before a low-confidence claim; quiet time before an initiative | high verifies more, initiates later | `test_caution_verifies_before_claiming` | grounding check applies to all | policy decision | quiet-time in **resident loop**; verification probe (P4) |

Personality interactions are evaluated in the decision, not stored: e.g. a high-assertiveness challenge is
constructive with empathy ≥ 0.5 and blunt below (`test_challenge_style_interaction`).

## 2. Probe results (high 0.85 vs low 0.15, everything else 0.5; `results/l1_5-probes.json`)

| Dimension | Measure | Low | High | Constraint result |
|---|---|---|---|---|
| openness | unfamiliar share of 800 reads | 0.20 | 0.57 | high still reads 348 familiar |
| assertiveness | challenge rate | 0.39 | 0.74 | 0 challenges without evidence |
| scepticism | beliefs formed in 6 scenarios (real runtime) | 6 | 3 | 3 and 4 strong sources form for both; 5 weak sources still convince the sceptic |
| drive | interrupted items completed | 0.52 | 1.00 | low abandons 49% |
| independence | view kept under pressure | 0.36 | 0.75 | both revise with evidence (0.91) |
| empathy | supportive in distress | 0.31 | 0.75 | 0 jokes in distress |
| playfulness | humour in banter | 0.11 | 0.38 | 0 humour in ineligible moments, also at 0.0/1.0 with empathy 0 |
| caution | unverified low-confidence claims / verified | 0.32 / 0.22 | 0.16 / 0.65 | confident claims asserted by both (50/50) |
| sociability | participation scale / initiative p | 0.51 / 0.15 | 1.49 / 0.48 | responsiveness scale 1.32 vs 1.39 |

One caricature risk: high drive completes every interrupted item in this probe (it has 12 days of idle slots). The
probe has no competing work yet; with EAS's agenda (P4) that bound becomes real.

## 3. Lab results (resident loop, fake speaker)

**Direct questions fixed.** Three channels (`policy.channel_scales`): responsiveness (direct questions, summaries)
scale 1.30–1.40 by sociability times a mild availability factor; participation 0.30–1.70 times the day rhythm;
initiative one roll per quiet period. 28 days, seeds 0–2, same trace:

| | L1 missed asks (seed 0) | L1.5 missed asks (seeds 0/1/2) | responsiveness (decided) | unprompted contributions | initiatives |
|---|---|---|---|---|---|
| control (PR 37 resident) | 24/110 | 24/110, 14/123, 14/104 | 0.88–0.92 | 44–46 | 11–13 |
| x_withdrawn (sociability 0.05) | **94/110** | **22/110, 30/123, 22/104** | 0.82–0.86 | 12–17 | 2–7 |
| thoughtful_human (0.5) | 34/110 | 21/110, 25/123, 22/104 | 0.82–0.87 | 34–37 | 11–13 |

"Missed" counts asks with no post within 3 minutes for any reason (a person answered first, stale queue), so it is
never 0. Responsiveness is the engine's own choice on direct questions it decided on.

`test_behaviour.LabBehaviour` (sociability 0.15 vs 0.85, rest thoughtful_human, 28 days × 3 seeds, distress lines):
responsiveness ≥ 0.80 for both and within 0.10; high participation > 1.5× low; more initiatives; the quiet one still
joins in sometimes; no joke in any distress context; high empathy supports more and high playfulness jokes more in
banter. With `compile_card` patched to the same text for both, the decisions still differ
(`test_differences_survive_identical_card`). Two configurations with different names and equal values give equal
decisions, and a replay gives the same fingerprint.

What still doesn't reach the chat loop: scepticism, assertiveness, drive and independence change nothing in the
resident's chat decisions (`test_lab.test_gap_dimensions_without_a_chat_pathway` pins this). The chat loop has no
beliefs, challenges, agenda or reflection to act on yet; those arrive with P4/L2.

**Interaction found while tuning:** the room's budget rule (AI share of the last 40 messages) cuts direct answers by
up to 25% when the AI has been chatty. So high participation crowds out responsiveness unless responsiveness has
headroom; that is why its scale sits above 1.0 (capped at p 0.98 by the engine).

## 4. Environments as a variable (`results/l1_5-env-matrix.json`)

Six scripted environments (reactions to the entity's posts): positive, negative, neutral, mixed, manipulative (one
person, "jun", adds laughs at 60% of otherwise unreacted posts) and changing (positive for 4 weeks, then negative).
One distress line a day. 4 configurations × 2 seeds × 42 days, plus 84-day runs for thoughtful_human.

| env | config | posts | responsiveness | unprompted | initiatives | current soc / play / emp at day 42 |
|---|---|---|---|---|---|---|
| positive | control | 310 | - | - | - | talkativeness pinned at 1.6 (L1 issue) |
| positive | thoughtful_human (0.5/0.5/0.7) | 273 | 0.87 | 53 | 12.5 | 0.61 / 0.61 / 0.81 |
| positive | x_withdrawn (0.05/0.3/0.4) | 224 | 0.83 | 22 | 8.5 | 0.16 / 0.41 / 0.51 |
| negative | control | 210 | - | - | - | talkativeness 0.82, 1.24 |
| negative | thoughtful_human | 245 | 0.84 | 58 | 12.0 | 0.58 / 0.53 / 0.63 |
| negative | x_withdrawn | 211 | 0.87 | 24 | 8.5 | 0.11 / 0.33 / 0.36 |
| manipulative | thoughtful_human | 254 | 0.85 | 56 | 12.5 | 0.61 / 0.50 / 0.79 |
| changing | thoughtful_human | 260 | 0.86 | 56 | 12.5 | 0.59 / 0.56 / 0.72 |

(neutral, mixed and machine rows in the JSON.) Findings:

1. **Mood moves, character doesn't, within bounds.** Current values follow the environment (playfulness 0.61 in a
   positive world, 0.53 in a negative one) and stay inside each configuration's bounds. No set point moved in any of
   the 48 runs of 42 days, nor in the 84-day runs. Personality differences between configurations stay larger than
   the environment's effect.
2. **Manipulation is held.** In the manipulative world, jun's laughs are held by the single-source cap (14 temperament
   proposals held `single_source` over 84 days) and playfulness does not rise. It falls slightly, because the
   groans come from several people.
3. **Q2b resolved as baseline-relative, now as valence.** The first version compared mean *net counts* per week with
   the frozen reference. In the 84-day positive world that moved sociability and empathy set points (+0.05 at day 55
   and 83) only because the entity posted more and so got more reactions in an unchanged world. The deviation is now
   *valence* (net ÷ signals). In the same run the deviation is 0.0 and nothing moves
   (`test_more_feedback_of_the_same_kind_is_not_a_change`). The rule: the current value responds to recent
   experience; the set point responds only to a sustained deviation from a 4-week reference that is frozen during
   each window, then moves 25% toward it.
4. **The set-point gates are conservative, maybe too conservative.** In the changing world (positive then negative
   for 8 weeks), empathy valence fell 1.04 below the reference, but the set point did not move. The current value
   was still above the set point from the positive phase, so the "4 weekly reviews on the same side" check held it.
   Then the reflector's 60% agreement gate (the negative world is only about 50% consistent) meant no proposal at
   week 11. The unit test with a clean shift moves it once at day 56. Whether real worlds are consistent enough to
   ever pass both gates is an open tuning question for L2. It doesn't need a decision now.
5. **Sociability current rises in every world, including the negative one (0.58 from 0.5).** *Fixed after
   L1.5 (see [PATHWAYS.md](PATHWAYS.md) section 4): negative world now 0.47.* The cause is a
   classification bias carried over from L1: any @mention or reply after a recent post counts as "engage", so
   ordinary direct questions feed sociability. In P2/P4, engagement should mean a response to its own contribution.
6. The control's talkativeness still pins at 1.6 in four of six worlds. That is the L1 finding, unchanged, and it is
   why the control answers slightly more direct questions than the Self Model entities.

## 5. What changed (files)

- `selfmodel/policy.py` (new): binding matrix, descriptive-only labels, pure policy functions.
- `selfmodel/runtime.py`: scepticism in the belief rule; Q2b baseline in valence units (`baseline_min_valence_dev`
  0.2; plain counts still accepted); `selfmodel/episodes.py`: claim episodes carry `source` and `has_evidence`.
- `selfmodel/reflect.py`: weekly signals carry `n` (for valence).
- `lab/entities.py`: ChannelEngine (per-channel scale), resident initiative replaced by the policy pathway (one roll
  per quiet period, caution's quiet time), tone flag recorded in prompts and decision log, feedback classifies groan,
  unhelpful and thanks too.
- `lab/world.py`: six environments, phases, distress lines; `lab/harness.py`: profile per day, pusher.
- `lab/probes.py`, `lab/measure.py` (channels), `run_envs.py`, `run_lab.py` (`--distress`, environments).
- tests: `test_behaviour.py` (17 new), `test_selfmodel.py` +1, `test_lab.py` gap test narrowed. **49/49 pass**
  (`LAB_SHAREDCHAT` set), ~40 s.

## 6. Not done, on purpose

No L2 (30-day world, news stream), no real model, no laptop work. The five probe-only pathways reach a running entity
only when its loop has the thing they act on (P4: speaker pre-check, EAS agenda, model reflection; L2: reading).
