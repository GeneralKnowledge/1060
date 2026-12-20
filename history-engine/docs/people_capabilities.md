# People capabilities

What a person in the village world can attempt, and whether the simulation lets them do it on their own.

The world is built from what people can do, not from the stories we want to see. A robbery, a flight to the forest
or a ruined merchant is never scripted. It happens when someone wants it, the world gives them the chance, the
simulation decides the outcome, and the outcome changes what happens later.

## World capability, not player capability

**Every capability available to a player must already exist as an autonomous capability of the world. The player
may choose an intention; the simulation owns opportunity, resolution, information and consequences.**

So the takeover interface, when it comes, only selects a person, lets the user state an intention, and passes that
intention into the same decision and resolution machinery every NPC uses. There are no separate RPG rules, no player
inventory, no protected player character and no privileged knowledge: the player inherits the character's knowledge
and misconceptions, not the simulation's truth. That is why the catalogue is audited without a player first, and
why the player-action test below stays "not built" until the interface exists.

## The five requirements

A capability is complete only when all five hold for an NPC with no player:

| Requirement | Question | How the check measures it today |
| --- | --- | --- |
| Intention | Can someone want it? | A pack situation offers it as a choice (or a world process does it to people) |
| Opportunity | Does the world give the chance? | The situation arises in real runs, or a forced-opportunity test finds one |
| Resolution | Does the simulation decide what happens? | The action is chosen and an outcome record is written |
| Consequences | Does it change the world? | A later record names it as a cause; for the key capabilities, a paired counterfactual |
| Continuation | Do others react, and does it last? | Those later records involve other people, and some come a year or more on |

Each capability gets three tests: an **NPC test** (it happens with no player), a **consequence-propagation test**
(links and counterfactuals) and a **player-action test** (the same capability chosen through the takeover interface
resolves the same way). The player-action test is not built, by design.

## Stages: available, observed, reliable, causal, emergent

A capability is not a frequent event. Murder should be possible, not common; a person can refuse a marriage and
never find another partner. So each capability is scored on five stages, in order, and its level is the number
passed before the first that fails:

| Stage | Meaning | How it is measured |
| --- | --- | --- |
| Available | It exists and its conditions can be met | It happens in some run, or a forced-opportunity test resolves it |
| Observed | It happened | Records in the 12 standard runs (4 scenarios x 3 seeds, 1060-1100) |
| Reliable | It happens at a plausible rate across runs | Rate per 1,000 person-years inside its expected band, in enough runs (below) |
| Causal | It creates consequences | 5%+ of its records cause a later one, 2%+ reach other people and 2%+ last a year; a paired counterfactual "shown" also counts, and one that is "not shown" overrides the links |
| Emergent | It combines with other systems into an unscripted story | 2%+ of its records (at least one) sit inside one causal chain, with causes and consequences, spanning 3+ kinds of record and 3+ years |

Expected bands (design values, not fitted; each capability names its band in `capabilities.toml`):

| Expected | Per 1,000 person-years | Runs of 12 it must appear in |
| --- | --- | ---: |
| rare (murder, poaching, flight) | 0.01 to 2 | 1 |
| occasional (most choices) | 0.2 to 50 | 6 |
| common (hunger, work, friendship) | 5 to 5,000 | 10 |

Two **targeted tests** (`python -m history_engine.people.capcheck`) catch what naturalistic runs miss:

- **Forced opportunity.** For every capability the pack offers that the factual runs never show, the action is
  chosen whenever it is among someone's options (up to three times). Does it resolve, and does anything follow? A
  perfectly built murder system must not look missing just because nobody had the reason in those seeds.
- **Paired counterfactuals.** The same seed twice: as it happened, and with one instance changed (a marriage
  blocked, a farmer hurt, a theft not done, a suspicion kept quiet, a grievance never formed). The people it touched
  should diverge more than random residents, and the consequences linked to it by cause should vanish. A cause link
  is evidence; the counterfactual is the test.

## Reputation is not standing

| Term | Meaning | In the village today |
| --- | --- | --- |
| Standing | Someone's economic or social position | A number per person; moves with work, debt and office |
| Reputation | What particular other people believe about them | Missing. Must be a per-observer belief, fed by witnesses, news, relationships and experience: his family knows he killed his brother; the next village knows only that a dangerous fugitive is about |
| Renown | How widely those beliefs are known | Missing |
| Trustworthiness | Whether others consider them reliable | Only the pair relationship's trust value |
| Infamy | Being known for wrongdoing | Missing (a "thief" flag exists but is not a belief others hold) |

## Reality, knowledge and belief

People act on what they believe, not on what is true. Every person has three layers that are never automatically
identical: **reality** (what happened), **knowledge** (what they heard, saw or lived) and **belief** (what they think
it means). Misleading information comes in kinds that need their own mechanisms: incomplete, outdated, incorrect,
misinterpreted, deliberately deceptive, misattributed, exaggerated, conflicting, superstitious, overconfident. A wrong
belief should sometimes lead somewhere better by luck, and a right one to disaster.

The rule the check enforces: **detection and decisions never read the underlying truth.** They use the person's
knowledge, beliefs, personality, experience and circumstances; the truth is for resolving outcomes only. The check's
`belief:truth_blind` row FAILs whenever a situation's detection or a choice reads another person's secret, and
`belief:other_state` lists the other facts about other people that choices read directly, for a person to judge.

The four permanent belief tests:

| Row | Test |
| --- | --- |
| `belief:interpretation` | Two people witness or hear the same event and hold different versions |
| `belief:false_accusation` | Someone is accused of a wrong they never did to the accuser, and it affects their life |
| `belief:rumour` | A version changes as it passes from teller to hearer |
| `belief:persistence` | Choices act on a false belief or untrue memory, including while someone close holds the truth |

## Conduct, not "crime"

What people do is sorted the way the society of the time would, not into one modern category. One act can fall in
several. The 100-person experiment reports each separately:

| Category | Examples (pack actions) |
| --- | --- |
| Against local law | theft, damage to property, violence, poaching, withholding dues, dodging a summons |
| Breach of obligation | withholding dues, dodging a creditor or a summons, running from a master, hiding grain |
| Socially condemned | an affair, slander, spreading gossip, insult |
| Harmful | theft, damage, violence, slander, revenge, seizing goods |
| Independence or defiance | leaving, resisting, refusing a match, asking for freedom |

## The 100-person experiment

Up to 100 residents aged 16+ are picked **when each run starts** and followed until death, leaving the village, or
the end, so people who die young are counted. The report gives person-years of exposure, deaths, departures and
those present at the end; and for every measure, how many of those without it were observed under 20 years (an
absence that may only be incomplete observation). More crime, mobility or personality change is not better; the
figures describe behaviour, not quality.

The catalogue is data: `history_engine/people/data/checks/capabilities.toml` (capabilities, scenarios, conduct,
interactions, counterfactuals). The audit runs in the permanent feature check:

```
python -m history_engine.people.capcheck --out build/capcheck                      # targeted tests, ~10 min
python -m history_engine.people.featurecheck --allow featurecheck_known.txt --capcheck build/capcheck/capcheck.json
```

Capability rows are WARN until causal, never FAIL, so the catalogue does not break the regression gate; a level
drop shows as worse in `--compare`. `belief:truth_blind` is a FAIL, because it is a rule.

## Audit, 2026-12-20

Same check, the same 12 configurations and seeds, and the same targeted tests (record scenario, seeds 1-3, 3
instances each) on both: **village now** = Working Village branch dywnt2 at 514823c; **baseline** = frozen PR 67
code 0e46e20. 92 capabilities in 11 areas (84 in the ten areas plus 8 in knowledge and belief); 4 are measured by
other rows.

| Level (stages passed in order) | Village now | Baseline |
| --- | ---: | ---: |
| 5 emergent | 22 | 28 |
| 4 causal | 7 | 3 |
| 3 reliable, not causal | 17 | 16 |
| 2 observed, rate off its band | 11 | 8 |
| 0 never seen, no forced opportunity found | 31 | 33 |
| measured elsewhere | 4 | 4 |

Stage by stage on the village branch: 57 available, 57 observed, 46 reliable, 39 causal, 36 emergent. Fewer reach
"emergent" than on the baseline (22 vs 28) mostly because more fail "reliable" first: the rate bands are design
values, not yet checked against history, so read level 2 as "happens, at a rate nobody has vetted".

What it says:

- **The forced-opportunity test found nothing hidden.** Every action the pack offers happened naturally in the three
  factual runs. The 31 capabilities at 0 are absent from the pack, not too rare to see: murder, assault, theft for
  gain, livestock theft, robbing travellers, poaching, foraging, hunting, fishing, fuel, apprenticeship, independent
  practice, skill, teaching, reputation, renown, trustworthiness, infamy, recognition, merchant, office, guild, gangs,
  fostering, abandoning a spouse, false accusation as a record, misinterpretation, omen, overconfidence.
- **Counterfactuals confirm marriage, and weaken three others.** Blocking a marriage changes the lives it touched
  far more than others' (0.74 vs 0.43, every instance), so marriage is causal, though no later record names it.
  A farmer badly hurt diverges only weakly (0.11 vs 0.01, 5 of 9) and hardly any linked record depends on it; a
  robbery not done changes the households a little more than others (0.47 vs 0.32, 5 of 9) and half its linked
  consequences vanish; keeping a suspicion quiet changes little; **a grievance never formed changes nothing**
  (0.00 vs 0.00), so the "grievance + retaliation" link the interaction row sees comes from other memories and
  events, not from one grievance.
- **Interactions:** grievance makes retaliation likelier (lift 2.4, 32% linked); richer and poorer households answer
  shortage differently (0.35 apart); hunger makes stealing three times likelier but only 11% of those thefts are
  linked to the hunger by cause; marriage roughly doubles later inheritance in the household but none is linked to
  it; injury does not change whether a household goes hungry (lift 1.0). Murder, apprenticeship: not testable.
- **Knowledge and belief already exist and work.** News is held in several versions (243 of 565 pieces heard by
  two or more), 620 beliefs changed from the teller's version, 5,623 of 27,628 beliefs held are false, choices act
  on false beliefs 482 times (the baseline: never), often while someone in the same household knows better. 7 of 11 accusations named someone with no recorded wrong
  against the accuser's household, and 3 of those led to something later for the accused; false accusation is real
  in the village but rare, and has no record of its own as a capability.
- **But detection reads the truth.** `t.secret:affair` is read about a million times in situation detection: the
  gossip and affair situations find affairs because they are true, not because anyone saw anything. This is the
  rule violation to fix first. Other direct reads to judge: a neighbour's surplus, health, standing, land, and the
  `thief` flag (a fact about someone, read by others as if known).
- **Scenarios:** only the injured farmer is possible (on the baseline, not even that: injury was not causal there).
  The young woman now lacks only reputation. The second son lacks murder, reputation, renown, foraging, hunting,
  robbing travellers and bereavement with consequences. The wrongly accused lacks false accusation as an event,
  trustworthiness, renown and recognition. The merchant and the apprentice lack their occupations.
- **The cohort.** 624 residents picked at the start (all who were 16+), followed 9,818 person-years: 496 died
  (median about 59), 128 left. Runs end in 1160, so nobody picked in 1060 is present at the end. 22% left the village,
  45% made an enemy, 44% borrowed, 28% broke local law, 52% breached an obligation, 19% did something condemned, 30%
  acted with independence or defiance, 62% changed in personality, 22% hold a causal story of 3+ years. Nobody can
  grow in skill.

## Catalogue

### Survival and everyday life

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Go hungry when food runs out (world process) | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 610.309 | 12 | 46.3% | 38.3% | 32.9% | 22.9% |  |
| Forage for wild food | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Hunt or snare game | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Fish | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Gather firewood and fuel | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Beg, borrow or barter | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 154.444 | 12 | 51.4% | 35.8% | 41.8% | 28.3% |  |
| Steal food from need | occasional | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 23.694 | 12 | 33.6% | 23.2% | 17.9% | 16.1% |  |
| Sleep rough or seek hospitality | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 38.961 | 12 | 74.8% | 67.4% | 53.0% | 29.6% |  |
| Get sick, injured or exhausted (world process) | common | 4/5 (available, observed, reliable, causal) | 3/5 (available, observed, reliable) | 15.039 | 12 | 75.7% | 73.3% | 42.1% | 0.1% |  |

### Work and making a living

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Work the fields, tend animals (world process) | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 257.737 | 12 | 65.4% | 53.7% | 43.0% | 25.7% |  |
| Practise a craft (smith, miller) | occasional | 3/5 (available, observed, reliable) | 0/5 | 12.342 | 12 | 3.6% | 2.7% | 3.2% | 0.6% |  |
| Become an apprentice | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Hire yourself out, work for others | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 65.794 | 12 | 45.2% | 40.1% | 31.7% | 17.9% |  |
| Make and sell goods | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 34.68 | 12 | 66.9% | 61.6% | 47.6% | 28.5% |  |
| Change occupation | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Fail, lose work or fall into debt | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 172.028 | 12 | 30.3% | 22.4% | 17.3% | 16.3% |  |

### Crime

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rob travellers | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Steal for gain, greed or spite (not from hunger) | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Steal livestock | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Trespass or poach | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Cheat someone (dodge a debt, withhold dues) | occasional | 3/5 (available, observed, reliable, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 32.303 | 12 | 4.0% | 2.0% | 2.0% | 2.4% |  |
| Damage property | rare | 2/5 (available, observed, causal, emergent) | 2/5 (available, observed, causal, emergent) | 9.95 | 12 | 52.7% | 11.3% | 41.5% | 35.8% | rate 9.95/1000 py outside the rare band 0.01-2.0 |
| Conceal evidence or a crime | rare | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 0.792 | 4 | 48.1% | 44.2% | 25.0% | 17.3% |  |
| Assault someone | rare | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 1.082 | 12 | 2.8% | 2.8% | 0.0% | 0.0% |  |
| Seriously injure someone by violence | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Attempt to kill someone | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Kill someone | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Be suspected, accused and punished | occasional | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 21.759 | 12 | 72.1% | 49.8% | 50.4% | 59.8% |  |
| Help someone escape justice | rare | 4/5 (available, observed, reliable, causal) | 3/5 (available, observed, reliable) | 0.564 | 4 | 21.6% | 8.1% | 10.8% | 0.0% |  |

### Fight and defend yourself

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Threaten or intimidate | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 41.323 | 12 | 51.5% | 19.0% | 32.4% | 32.8% |  |
| Fight over an insult | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 55.814 | 12 | 40.6% | 7.9% | 28.2% | 28.4% |  |
| Defend family or property | occasional | 5/5 (available, observed, reliable, causal, emergent) | 2/5 (available, observed, causal, emergent) | 3.687 | 12 | 33.5% | 31.8% | 24.0% | 8.7% |  |
| Feud and take revenge | occasional | 3/5 (available, observed, reliable, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 30.901 | 12 | 62.6% | 22.9% | 42.5% | 35.7% |  |
| Form a gang or band | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Join a military force, fight in battle | occasional | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 2.575 | 12 | 52.1% | 42.0% | 39.6% | 15.4% |  |
| Desert, dodge service or surrender | rare | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 0.244 | 6 | 18.8% | 6.2% | 18.8% | 12.5% |  |

### Build or destroy relationships

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Make friends and enemies | common | 3/5 (available, observed, reliable, emergent) | 3/5 (available, observed, reliable, emergent) | 306.541 | 12 | 3.7% | 0.4% | 2.7% | 2.6% |  |
| Court someone | common | 2/5 (available, observed, causal) | 3/5 (available, observed, reliable) | 3.565 | 12 | 59.0% | 49.6% | 20.1% | 0.0% | rate 3.57/1000 py outside the common band 5.0-5000.0 |
| Marry or refuse marriage | common | 4/5 (available, observed, reliable, causal) | 3/5 (available, observed, reliable) | 12.83 | 12 | 0.0% | 0.0% | 0.0% | 0.0% |  |
| Have children (world process) | common | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 24.364 | 12 | 0.9% | 0.6% | 0.5% | 0.0% |  |
| Abandon a spouse | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Adopt or foster children | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Reconcile | occasional | 3/5 (available, observed, reliable, emergent) | 3/5 (available, observed, reliable, emergent) | 20.189 | 12 | 13.5% | 0.5% | 9.4% | 10.0% |  |
| Betray someone | rare | 2/5 (available, observed, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 3.139 | 12 | 43.7% | 10.7% | 34.5% | 35.9% | rate 3.14/1000 py outside the rare band 0.01-2.0 |
| Care for a sick child or an old relative | occasional | 4/5 (available, observed, reliable, causal) | 4/5 (available, observed, reliable, causal) | 14.689 | 12 | 9.5% | 8.5% | 6.6% | 0.0% |  |

### Community life

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Visit markets and fairs | occasional | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 3.992 | 12 | 0.0% | 0.0% | 0.0% | 0.0% |  |
| Gossip and spread rumours | occasional | 3/5 (available, observed, reliable, emergent) | 3/5 (available, observed, reliable, emergent) | 3.779 | 12 | 12.9% | 1.2% | 8.9% | 8.5% |  |
| Worship (church, prayer) | common | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 24.227 | 12 | 0.0% | 0.0% | 0.0% | 0.0% |  |
| Take part in the church's life (holy days, alms, tithe, pilgrimage, the priest's counsel) | occasional | 2/5 (available, observed) | 2/5 (available, observed) | 0.076 | 3 | 80.0% | 0.0% | 40.0% | 0.0% | rate 0.08/1000 py outside the occasional band 0.2-50.0 |
| Join communal festivals and feasts | common | 3/5 (available, observed, reliable) | 2/5 (available, observed) | 454.433 | 12 | 0.4% | 0.0% | 0.2% | 0.0% |  |
| Witness disputes and events | rare | 3/5 (available, observed, reliable, emergent) | 2/5 (available, observed, emergent) | 1.371 | 12 | 12.2% | 0.0% | 10.0% | 3.3% |  |
| Ask for help, offer hospitality | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 81.808 | 12 | 40.4% | 29.8% | 31.4% | 20.9% |  |
| Hold a reputation: what particular others believe about you (per observer, not one score) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Become known beyond those who met you (how widely a reputation travels) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Be thought reliable or unreliable by others | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Be known for wrongdoing (thief, killer, fugitive) | rare | 2/5 (available, observed, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 3.322 | 12 | 76.6% | 51.4% | 58.7% | 67.4% | rate 3.32/1000 py outside the rare band 0.01-2.0 |

### Experience the unexpected

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Be recognised far from home by someone who knows your past | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |

### Community life

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Join a guild or association | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |

### Travel and migrate

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Visit another settlement | common | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 70.243 | 12 | 63.3% | 44.3% | 45.3% | 33.4% |  |
| Run away from home or a master | rare | 2/5 (available, observed, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 2.727 | 12 | 89.4% | 38.0% | 77.1% | 46.9% | rate 2.73/1000 py outside the rare band 0.01-2.0 |
| Seek work elsewhere | occasional | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 24.242 | 12 | 90.3% | 62.0% | 82.1% | 67.0% |  |
| Become a travelling merchant or carter | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Flee a feud, an accusation or an army | rare | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 1.905 | 12 | 83.2% | 39.2% | 73.6% | 67.2% |  |
| Come home again | occasional | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 23.465 | 12 | 59.3% | 59.3% | 43.6% | 55.9% |  |

### Pursue status and power

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Seek a patron, enter a lord's service | occasional | 4/5 (available, observed, reliable, causal) | 3/5 (available, observed, reliable) | 1.417 | 12 | 29.0% | 24.7% | 23.7% | 0.0% |  |
| Petition a lord | occasional | 4/5 (available, observed, reliable, causal) | 4/5 (available, observed, reliable, causal) | 5.424 | 12 | 29.2% | 14.3% | 23.3% | 2.0% |  |
| Acquire land or property | occasional | 5/5 (available, observed, reliable, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 15.405 | 12 | 68.3% | 49.6% | 52.4% | 62.3% |  |
| Challenge an inheritance | rare | 5/5 (available, observed, reliable, causal, emergent) | 0/5 | 0.488 | 11 | 71.9% | 65.6% | 43.8% | 40.6% |  |
| Become a local official (reeve, juror) | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Resist or rebel against a lord | rare | 2/5 (available, observed, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 2.819 | 12 | 88.1% | 49.2% | 69.2% | 66.5% | rate 2.82/1000 py outside the rare band 0.01-2.0 |
| Change allegiance | rare | 2/5 (available, observed, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 2.255 | 12 | 54.1% | 12.8% | 43.2% | 50.0% | rate 2.26/1000 py outside the rare band 0.01-2.0 |

### Learn and change

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Acquire skill through practice | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Instruct someone (teach a skill) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Practise a trade on your own account | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Turn to or away from religion | occasional | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 24.227 | 12 | 0.0% | 0.0% | 0.0% | 0.0% |  |
| Become bitter, bold, forgiving (personality change) (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  | no record of its own; measured by personality:coherence |
| Change habits after a loss or trauma | occasional | 3/5 (available, observed, reliable) | 2/5 (available, observed) | 49.841 | 12 | 1.0% | 1.0% | 0.7% | 0.9% |  |

### Experience the unexpected

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Survive a famine or epidemic (world process) | occasional | 4/5 (available, observed, reliable, causal) | 4/5 (available, observed, reliable, causal) | 3.779 | 12 | 91.9% | 88.7% | 68.5% | 0.0% |  |
| Lose a parent, spouse or child | common | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 56.774 | 12 | 0.9% | 0.9% | 0.6% | 0.8% |  |
| Be falsely accused | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | offered, and its situation arises 29 times, but nobody ever does it |
| Discover a secret | rare | 2/5 (available, observed, causal, emergent) | 5/5 (available, observed, reliable, causal, emergent) | 4.068 | 12 | 36.3% | 8.2% | 28.1% | 25.5% | rate 4.07/1000 py outside the rare band 0.01-2.0 |
| Be caught in a war | occasional | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 24.029 | 12 | 4.4% | 3.4% | 2.7% | 1.7% |  |
| Witness a major historical event | rare | 2/5 (available, observed, causal) | 2/5 (available, observed, causal) | 9.112 | 12 | 52.2% | 52.2% | 13.4% | 0.2% | rate 9.11/1000 py outside the rare band 0.01-2.0 |
| Have a chance change your life | rare | 2/5 (available, observed, causal, emergent) | 2/5 (available, observed, causal, emergent) | 15.938 | 12 | 63.6% | 62.0% | 51.4% | 56.4% | rate 15.94/1000 py outside the rare band 0.01-2.0 |

### Knowledge and belief

| Capability | Expected | Village now | Baseline | Per 1,000 py | Runs | Caused | Reach others | Lasts 1y+ | Emergent | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Hear news, from a witness, a traveller or gossip | common | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Misread what was seen or heard (half a conversation, a gesture taken as an insult) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | nothing in the pack offers it |
| Lie or deceive to protect yourself or move someone | occasional | 3/5 (available, observed, reliable) | 3/5 (available, observed, reliable) | 9.493 | 12 | 4.0% | 3.7% | 2.1% | 1.4% |  |
| Pass on a story changed (exaggerated, misattributed, half remembered) (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  | no record of its own; measured by belief:rumour |
| Hear two trusted accounts that disagree (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  | no record of its own; measured by belief:interpretation |
| Read an omen into misfortune (superstition) | rare | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Trust past experience too far (it worked before, it will again) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | matched on text only; nothing in the pack names it |
| Act on news that was true once and is not now |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  | no record of its own; measured by belief:persistence |

## Acceptance scenarios

Could an NPC, with no player, live each of these? Possible only when every capability it needs is available and causal. None is scripted.

| Row | Village now | Baseline |
| --- | --- | --- |
| `scenario:second_son` WARN | 6 of 13 capabilities it needs are available and causal: missing murder (0/5), reputation (0/5), forage (0/5), hunt (0/5), rob_travellers (0/5), bereavement (3/5), renown (0/5) | WARN: 5 of 13 capabilities it needs are available and causal: missing inheritance_dispute (0/5), murder (0/5), reputation (0/5), forage (0/5), hunt (0/5), rob_travellers (0/5), bereavement (3/5), renown (0/5) |
| `scenario:independent_woman` WARN | 6 of 7 capabilities it needs are available and causal: missing reputation (0/5) | WARN: 5 of 7 capabilities it needs are available and causal: missing marry (3/5), reputation (0/5) |
| `scenario:ruined_merchant` WARN | 4 of 7 capabilities it needs are available and causal: missing merchant (0/5), market (3/5), theft_gain (0/5) | WARN: 4 of 7 capabilities it needs are available and causal: missing merchant (0/5), market (3/5), theft_gain (0/5) |
| `scenario:injured_farmer` PASS | 7 of 7 capabilities it needs are available and causal | WARN: 6 of 7 capabilities it needs are available and causal: missing sickness_injury (3/5) |
| `scenario:runaway_apprentice` WARN | 4 of 8 capabilities it needs are available and causal: missing apprentice (0/5), practise_skill (0/5), independent_practice (0/5), craft (3/5) | WARN: 4 of 8 capabilities it needs are available and causal: missing apprentice (0/5), practise_skill (0/5), independent_practice (0/5), craft (0/5) |
| `scenario:wrongly_accused` WARN | 7 of 11 capabilities it needs are available and causal: missing false_accusation (0/5), trustworthiness (0/5), renown (0/5), recognised (0/5) | WARN: 7 of 11 capabilities it needs are available and causal: missing false_accusation (0/5), trustworthiness (0/5), renown (0/5), recognised (0/5) |

## Capability interactions

For each A, does B follow more often than for a matched resident without A, and is it linked by causes? Shown = lift 1.5+ and 20%+ linked.

| Row | Village now | Baseline |
| --- | --- | --- |
| `interaction:hunger_theft` WARN | weak: B follows A in 8.5% of 11310 cases vs 2.6% for matched controls (lift 3.30); 11% of A-then-B pairs are linked by causes | WARN: weak: B follows A in 2.2% of 15244 cases vs 0.5% for matched controls (lift 4.75); 6% of A-then-B pairs are linked by causes |
| `interaction:grievance_retaliation` PASS | shown: B follows A in 54.1% of 2240 cases vs 22.8% for matched controls (lift 2.37); 32% of A-then-B pairs are linked by causes | PASS: shown: B follows A in 55.0% of 2869 cases vs 12.5% for matched controls (lift 4.38); 43% of A-then-B pairs are linked by causes |
| `interaction:injury_household` WARN | not shown: B follows A in 66.7% of 9 cases vs 66.7% for matched controls (lift 1.00); 0% of A-then-B pairs are linked by causes | WARN: not shown: B follows A in 60.0% of 5 cases vs 100.0% for matched controls (lift 0.60); 0% of A-then-B pairs are linked by causes |
| `interaction:marriage_inheritance` WARN | weak: B follows A in 6.7% of 359 cases vs 3.1% for matched controls (lift 2.18); 0% of A-then-B pairs are linked by causes | WARN: not testable: B never happens (735 A, 0 B records) |
| `interaction:murder_witness` WARN | not testable: A never happens (0 A, 20 B records) | WARN: not testable: A never happens (0 A, 7 B records) |
| `interaction:reputation_encounter` WARN | weak: B follows A in 12.4% of 113 cases vs 7.1% for matched controls (lift 1.75); 7% of A-then-B pairs are linked by causes | WARN: weak: B follows A in 14.0% of 57 cases vs 7.0% for matched controls (lift 2.00); 0% of A-then-B pairs are linked by causes |
| `interaction:apprenticeship_practice` WARN | not testable: A never happens (0 A, 0 B records) | WARN: not testable: A never happens (0 A, 0 B records) |
| `interaction:shortage_wealth` PASS | 42385 choices in hunger, lean times or debt: the lowest and highest third by standing choose differently by 0.35 (total variation; 0 = identical). Poorest most often: hunger_alone|endure 4246, hunger|borrow 2592, hunger|endure 1235; richest: hunger_alone|endure 2558, lean_times|go_without 2529, hunger|borrow 2182 | PASS: 36900 choices in hunger, lean times or debt: the lowest and highest third by standing choose differently by 0.44 (total variation; 0 = identical). Poorest most often: hunger_alone|endure 3043, lean_times|go_without 1721, debt_due|avoid_creditor 1315; richest: lean_times|go_without 5082, lean_times|take_in_spinning 1890, hunger_alone|endure 1792 |

## Knowledge and belief

People act on what they believe, not what is true.

| Row | Village now | Baseline |
| --- | --- | --- |
| `belief:interpretation` PASS | 243 of 565 pieces of news heard by 2+ people are held in 2+ versions; 163 of 3654 events remembered by 2+ people are remembered as true by one and untrue by another; 1542 untrue memories at the end | PASS: 290 of 566 pieces of news heard by 2+ people are held in 2+ versions; 253 of 7732 events remembered by 2+ people are remembered as true by one and untrue by another; 3533 untrue memories at the end |
| `belief:rumour` PASS | 620 of 26999 beliefs passed on by word of mouth differ from the teller's version; 5623 of 27628 beliefs held are false | PASS: 1421 of 51633 beliefs passed on by word of mouth differ from the teller's version; 11002 of 52261 beliefs held are false |
| `belief:false_accusation` PASS | 7 of 11 accusations (suspicion, robbery, gossip) name someone with no recorded wrong against the accuser's household; 3 of those lead to a later record about the accused | PASS: 5 of 5 accusations (suspicion, robbery, gossip) name someone with no recorded wrong against the accuser's household; 4 of those lead to a later record about the accused |
| `belief:persistence` PASS | choices read a false belief 482 times and an untrue memory 0 times (situation detection: 19183 / 0); 9142 false-belief reads came while someone in the same household held the true version | WARN: choices read a false belief 0 times and an untrue memory 0 times (situation detection: 52190 / 0); 33660 false-belief reads came while someone in the same household held the true version |
| `belief:truth_blind` FAIL | 1013912 reads of another person's secret while detecting or deciding: t.secret:affair|detect 1013912 | FAIL: 3901713 reads of another person's secret while detecting or deciding: t.secret:affair|detect 3901713 |
| `belief:other_state` INFO | 465081 reads of another person's or household's state while detecting or deciding: th.surplus|detect 333915, t.health|detect 112608, t.flag:thief|decide 16768, t.is_head|detect 842, t.standing|decide 338, th.land|decide 234, t.flag:talked_about|decide 234, th.land|detect 142 | INFO: 618053 reads of another person's or household's state while detecting or deciding: th.surplus|detect 335577, t.health|detect 279957, t.standing|decide 1296, th.land|decide 1223 |

## The 100-person experiment (cohort picked at the start)

Counts of people across 12 runs; descriptions of behaviour, not scores.

| Row | Village now | Baseline |
| --- | --- | --- |
| `society:cohort` INFO | 624 residents aged 16+ picked when each run starts (of 624 eligible), followed 9818 person-years (15.7 each): 496 died (median of run medians 59 years old), 128 left the village (counted from leaving), 0 present at the end | INFO: 624 residents aged 16+ picked when each run starts (of 624 eligible), followed 13718 person-years (22.0 each): 546 died (median of run medians 64 years old), 78 left the village (counted from leaving), 0 present at the end |
| `society:left_household` INFO | 104 of 624 (17%) left the household they started in; of the 520 without it, 339 were observed under 20 years | INFO: 52 of 624 (8%) left the household they started in; of the 572 without it, 266 were observed under 20 years |
| `society:left_village` INFO | 140 of 624 (22%) left the village (migrated, ran away, joined a retinue, fled); of the 484 without it, 289 were observed under 20 years | INFO: 78 of 624 (12%) left the village (migrated, ran away, joined a retinue, fled); of the 546 without it, 219 were observed under 20 years |
| `society:changed_occupation` INFO | 48 of 624 (8%) held two or more occupations; of the 576 without it, 397 were observed under 20 years | INFO: 58 of 624 (9%) held two or more occupations; of the 566 without it, 267 were observed under 20 years |
| `society:lasting_relationship` INFO | 615 of 624 (99%) married or kept a close bond (affection 0.5+); of the 9 without it, 9 were observed under 20 years | INFO: 608 of 624 (97%) married or kept a close bond (affection 0.5+); of the 16 without it, 16 were observed under 20 years |
| `society:local_law` INFO | 176 of 624 (28%) broke local law (theft, damage, violence, poaching, dues withheld, summons dodged); of the 448 without it, 313 were observed under 20 years | INFO: 128 of 624 (21%) broke local law (theft, damage, violence, poaching, dues withheld, summons dodged); of the 496 without it, 237 were observed under 20 years |
| `society:obligation` INFO | 324 of 624 (52%) breached an obligation (dues, debts, service, a master); of the 300 without it, 211 were observed under 20 years | INFO: 217 of 624 (35%) breached an obligation (dues, debts, service, a master); of the 407 without it, 196 were observed under 20 years |
| `society:condemned` INFO | 116 of 624 (19%) did something the community condemns (affair, slander, spreading gossip, insult); of the 508 without it, 360 were observed under 20 years | INFO: 286 of 624 (46%) did something the community condemns (affair, slander, spreading gossip, insult); of the 338 without it, 161 were observed under 20 years |
| `society:harm` INFO | 261 of 624 (42%) harmed someone (theft, damage, violence, slander, revenge, seizing goods); of the 363 without it, 261 were observed under 20 years | INFO: 327 of 624 (52%) harmed someone (theft, damage, violence, slander, revenge, seizing goods); of the 297 without it, 142 were observed under 20 years |
| `society:defiance` INFO | 185 of 624 (30%) acted with independence or defiance (left, resisted, refused a match, asked freedom); of the 439 without it, 281 were observed under 20 years | INFO: 143 of 624 (23%) acted with independence or defiance (left, resisted, refused a match, asked freedom); of the 481 without it, 218 were observed under 20 years |
| `society:victim_local_law` INFO | 165 of 624 (26%) were the victim of someone breaking local law; of the 459 without it, 345 were observed under 20 years | INFO: 131 of 624 (21%) were the victim of someone breaking local law; of the 493 without it, 255 were observed under 20 years |
| `society:victim_harm` INFO | 280 of 624 (45%) were harmed by someone; of the 344 without it, 259 were observed under 20 years | INFO: 312 of 624 (50%) were harmed by someone; of the 312 without it, 165 were observed under 20 years |
| `society:indebted` INFO | 277 of 624 (44%) borrowed or worked off a debt; of the 347 without it, 243 were observed under 20 years | INFO: 134 of 624 (21%) borrowed or worked off a debt; of the 490 without it, 213 were observed under 20 years |
| `society:social_mobility` INFO | 280 of 624 (45%) rose or fell in standing by 0.15+ (economic and social position, not reputation); of the 344 without it, 268 were observed under 20 years | INFO: 176 of 624 (28%) rose or fell in standing by 0.15+ (economic and social position, not reputation); of the 448 without it, 227 were observed under 20 years |
| `society:enemy` INFO | 279 of 624 (45%) made an enemy (rivalry 0.4+); of the 345 without it, 245 were observed under 20 years | INFO: 323 of 624 (52%) made an enemy (rivalry 0.4+); of the 301 without it, 149 were observed under 20 years |
| `society:reconciled` INFO | 192 of 624 (31%) reconciled with someone; of the 432 without it, 302 were observed under 20 years | INFO: 272 of 624 (44%) reconciled with someone; of the 352 without it, 187 were observed under 20 years |
| `society:personality_change` INFO | 385 of 624 (62%) changed in personality (summed drift 0.3+); of the 239 without it, 197 were observed under 20 years | INFO: 3 of 624 (0%) changed in personality (summed drift 0.3+); of the 621 without it, 275 were observed under 20 years |
| `society:skill_growth` WARN | 0 of 624 (0%) grew in skill through practice; of the 624 without it, 423 were observed under 20 years | WARN: 0 of 624 (0%) grew in skill through practice; of the 624 without it, 277 were observed under 20 years |
| `society:multi_year_story` INFO | 137 of 624 (22%) hold one causal chain of 3+ years through 3+ kinds of record; of the 487 without it, 327 were observed under 20 years | INFO: 80 of 624 (13%) hold one causal chain of 3+ years through 3+ kinds of record; of the 544 without it, 264 were observed under 20 years |

## Targeted tests

Record scenario, seeds [1, 2, 3], 3 instances per seed, 120 months compared. Divergence = share of a person's records in the 10 years after that differ between the two runs.

### Village now

| Test | Verdict | Instances | Touched diverge | Others diverge | Touched more | Linked consequences vanished |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A marriage happens versus it does not | shown | 9 | 0.74 | 0.43 | 100% | no linked records |
| A farmer is badly hurt versus stays healthy | weak | 9 | 0.11 | 0.01 | 56% | 2% of 64 |
| A household is robbed versus not | weak | 9 | 0.47 | 0.32 | 56% | 47% of 17 |
| Someone who suspects a wrong acts on it versus keeps quiet | weak | 4 | 0.03 | 0.00 | 75% | 100% of 5 |
| A person forms a grievance versus does not | not shown | 9 | 0.00 | 0.00 | 22% | no linked records |

Forced opportunities (offered by the pack, never seen in the factual runs):

| Capability | Times forced | Resolves | Led somewhere | Reached others | Example |
| --- | ---: | --- | ---: | ---: | --- |

### Baseline

| Test | Verdict | Instances | Touched diverge | Others diverge | Touched more | Linked consequences vanished |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A marriage happens versus it does not | weak | 9 | 0.53 | 0.33 | 67% | no linked records |
| A farmer is badly hurt versus stays healthy | not shown | 8 | 0.00 | 0.00 | 0% | no linked records |
| A household is robbed versus not | weak | 9 | 0.01 | 0.00 | 56% | 24% of 29 |
| Someone who suspects a wrong acts on it versus keeps quiet | shown | 1 | 0.25 | 0.14 | 100% | 100% of 5 |
| A person forms a grievance versus does not | weak | 9 | 0.01 | 0.00 | 44% | no linked records |

Forced opportunities (offered by the pack, never seen in the factual runs):

| Capability | Times forced | Resolves | Led somewhere | Reached others | Example |
| --- | ---: | --- | ---: | ---: | --- |

## Order of work

The order follows what unlocks the most other capabilities, not what is cheapest (the user's review, 2026-12-20).

1. **Consequences of existing life events.** Marriage, children, bereavement, faith, festivals, markets, crafts,
   friendships and cheating already happen; make them change later decisions and other people's lives. The
   marriage counterfactual shows marriage does change lives, but no later record names it as a cause, so the
   chronicle cannot explain what it changed.
2. **Knowledge, belief, reputation and violence.** Remove truth reads from detection (`t.secret:affair`: the gossip
   situations find affairs because they are true, not because anyone saw anything), reputation as a per-observer
   belief, misinterpretation, deception and rumour with consequences, then murder, assault, theft for gain, robbery,
   witnesses, evidence and accusation. This unlocks the second son and the wrongly accused.
3. **Skills, apprenticeships and occupations.** Contracts, masters, instruction, practice, skill that rises,
   changing occupation, teaching.
4. **Woodland and regional livelihoods.** Foraging, hunting, fishing, fuel, poaching, travelling merchants, road
   encounters, outlaw bands, on the routes graph.
5. **Institutions and social organisation.** Reeves, jurors, guilds, local authority, formal obligations,
   organised groups.

Then the takeover interface, which adds nothing but the player-action test.

## Tests for each capability

| Test | Status |
| --- | --- |
| NPC test (happens with no player) | Feature check, every full run (stages available, observed, reliable) |
| Consequence-propagation test | Feature check (causal, emergent) and capcheck's paired counterfactuals |
| Targeted opportunity test | capcheck's forced opportunities, for anything offered but never seen |
| Interaction test | Feature check's interaction rows |
| Belief tests | Feature check's belief rows; `belief:truth_blind` is a rule and FAILs |
| Player-action test | Not built: needs the takeover interface. The same capability chosen by a player must go through the same situation, action and resolver as an NPC's, and be scored by the same rows |
| Acceptance scenarios | Feature check: possible or not, with the missing capabilities named |
