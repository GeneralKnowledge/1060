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

## Causal credit

**An event does not earn causal credit because another event happens after it. The later event must depend on
it.** A cause link in the records is evidence; a paired counterfactual (the same seed with the event removed) is
the test. The audit found the two disagree: grievance predicts retaliation in the records, but removing one
grievance changes nothing; marriage changes lives in the counterfactual, but no later record names it. Both are
failures of the chronicle, in opposite directions.

Causes are typed, not free text. Each link in `Record.cause` should carry its kind in `Record.cause_types`
(cause id to type), and the check's `causes:typed` row measures how many do:

| Cause type | Example |
| --- | --- |
| physical | an injury prevents someone working |
| economic | a debt forces someone to sell |
| social | an enemy refuses help |
| informational | a rumour causes suspicion |
| psychological | fear makes someone flee |
| institutional | a summons makes someone leave |
| environmental | a poor harvest causes hunger |

A belief can be a cause in its own right. When a neighbour sees a farmer carrying sacks at night (he is selling
grain to pay a debt) and decides he is hiding grain from the village, the chronicle keeps two causal histories: the
physical event caused the observation; the false belief caused the later social decisions (an employer who will
not hire him, a household that loses income, a departure). The belief's record, not the truth, is what those
decisions cite, with type `informational`.

Every chronicle entry should also say what kind of claim it is, never collapsed into one certainty score:
**observed** (the event occurred), **reported** (someone claims it), **believed** (a particular person accepts it),
**causally linked** (a later record depends on it), **counterfactually supported** (changing it changes what
follows). The visual's three-perspective view (reality, each person's knowledge, each person's belief, then who
changed their opinion, repeated the story, acted on it, suffered or benefited) is built from these.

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
| Emergent | It combines with other systems into an unscripted story | 2%+ of its records (at least one) sit inside one causal chain, with causes and consequences, spanning 3+ kinds of record and 3+ years. Reported with `emergence_count` (qualifying records) and `emergence_effective_runs` (independent runs that have one), so one exceptional chain is not read as a repeatable behaviour |

Rates are given per 1,000 person-years overall and, for chosen capabilities, against opportunity: how often the
action was offered, to how many people, their eligible person-years, and the conversion from offer to action. That
separates a missing opportunity system (never offered) from an action that is correctly rare (offered, seldom taken).

Expected bands (design values; each capability names its band in `capabilities.toml`). They are to be fitted to
historical plausibility and the simulation's opportunity structure, never adjusted to make more capabilities pass:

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

## Cultural memory: carried know-how

**The world remembers only what its people, objects and institutions manage to preserve, and sometimes it forgets
something important.** People carry techniques, rumours, secrets, routes, beliefs, grudges, warnings and stories
about others. When they move, these move with them; when they teach, they spread; when they die, some vanish.

A technique is a record of its own, kept on the people who hold it (`Person.techniques`, read by the check):

| Property | Meaning |
| --- | --- |
| technique | milling, ironworking, weaving, ... |
| known by | the people who hold it |
| proficiency | how well each can do it (knowing how it works is not being able to do it) |
| learned from | a person, watching, a written text, a working example, a tool |
| requirements | tools, materials, facilities (access is separate from knowledge) |
| local availability | whether it can be practised here |

The rule: **a technique never spreads because the simulation knows another place has it.** It spreads through a
person, instruction, observation or another modelled means of transmission. Death does not automatically erase it:
an apprentice, written instructions, a working example or a tool can outlast the holder.

Checks: `culture:<technique>` gives, per technique, the run-years it was available, how often the village lost and
regained it, how many held it, how many were taught by a person, how many outlived their teacher, and how often it
was used. `culture:techniques` warns while nobody carries any. `belief:theft_knowledge` asks whether a theft cites
how the thief knew of the store (a visit, work, kinship, gossip).

The **lost-miller** acceptance scenario puts these together. The village loses its only miller and the mill stops.
A household feels the loss of milling. A newcomer who knows the technique arrives, someone learns from them, and the
mill works again. The newcomer leaves or dies, and the village keeps the skill because it was passed on. Three
counterfactuals must give materially different futures, not just different logs: the newcomer never arrives; nobody
learns from them; the original miller had trained an apprentice. A fourth tests theft: a visit that shows where
the stores are, versus no visit. These four are in `capabilities.toml` as specifications, reported "not testable"
until the mechanics exist. Ashford has no miller in any run today (`situation:mill_queue` never fires), so the
scenario starts from a real gap.

## Audit, 2026-12-20 (second pass)

Both runs used the same check, the same 12 configurations and seeds, and the same targeted tests (record scenario,
seeds 1-3, three instances each):

- **Village:** the Working Village branch dywnt2 at c3c7b4a, whose simulation is dc6a056 (truth-leak fix,
  per-observer reputation, gossip, signs of affairs).
- **Baseline:** frozen PR 67 code 0e46e20.

The catalogue has 97 capabilities in 12 areas; 6 are measured by other rows.

| Level (stages passed in order) | Village | Baseline |
| --- | ---: | ---: |
| 5 emergent | 41 | 28 |
| 4 causal | 5 | 3 |
| 3 reliable, not causal | 5 | 16 |
| 2 observed, rate outside its band | 8 | 8 |
| 0 never seen, never offered | 32 | 36 |
| measured elsewhere | 6 | 6 |

On the village, stage by stage: 59 available, 59 observed, 51 reliable, 54 causal and 52 emergent.

**What changed since the first pass**

- **Truth-blind detection is fixed on the village.** Nothing reads another person's secret any more, and the
  acceptance probe passes: an affair nobody saw is found 0 times, against 5 times when signs are on. The baseline
  still fails, with 38 finds and millions of reads.
- **Marriage is now accepted end to end.** Its counterfactual is shown: touched lives diverge 0.77 against 0.55 for
  others. Of the consequences linked to it, 92% of 366 vanish without it. It also reaches level 5 in the catalogue.
  Robbery is accepted too: shown, with 70% of 123 linked consequences vanishing. Injury is shown (0.39 against
  0.22), but its linked records are generic, so read the divergence there.
- **The causal-credit principle bites.**
  - Friendship and worship records name later records as caused by them (26% each). Yet removing one changes
    nothing in the counterfactual (0.00 against 0.00), so the check refuses them the causal stage.
  - A grievance never formed also changes nothing, though grievance "predicts" retaliation (lift 2.9).
  - These are the cases the review warned about: plausible links without dependence.
- **Low-count emergence is flagged.** Each capability now reports emergence_count and emergence_effective_runs.
  Four reach level 5 from fewer than half the runs: concealment (13 chains in 4 runs), assault (4 in 3), desertion
  (7 in 5) and deception (21 in 4). Treat them as possible, not yet repeatable.
- **Rates are stratified by opportunity.** For chosen capabilities the report gives offers, people offered,
  eligible person-years and conversion. No offered capability converts below 2%: what is rare is rare because it
  is seldom offered, not seldom chosen.
- **Typed causes are not built yet.** 0 of 357,832 cause links say what kind of cause they are.
- **Thefts mostly don't say how the thief knew.** 529 of 1,541 thefts cite a record that put the thief with the
  victim's household beforehand.
- **Cultural memory is not built.** No one carries a technique, and the lost-miller scenario lacks newcomers with
  know-how, learning, apprenticeship and teaching.

## Investigation: false accusation (2026-12-20 15:18 question)

The review asked why "be falsely accused" scored 0/5 when its situation was offered 29 times. The cause was the
check: its matcher looked for `accuse` or `confront` with an innocent outcome. The village's court action is called
`accuse_at_court` and writes its verdict into the record's outcome ("court: innocent, convicted with chance N%"), so
nothing ever matched. The village thread found the same. The matcher now reads the court outcome, plus `protest`,
a suspected spouse's answer when there is no affair. With the fix, the village shows 206 false-accusation records in
all 12 runs, and 95% of them cause something later.

To answer the review's questions, I recorded every choice in the robbed, suspicion and gossip situations. This was
three seeds, 1060-1100, without the engine feed, on the village branch (dc6a056):

| Question | Answer |
| --- | --- |
| Why does nobody choose it? | People do choose it. In the robbed situation, 31 of 100 victims went to the hundred court; 38 let it lie and 31 watched quietly. The median score gap between "accuse" and the chosen option was 0.39, and the accusers were vindictive, proud or upright people, sometimes "thinks them a thief". |
| Is the accusation using the accuser's beliefs, or the truth? | Their beliefs. The suspect is picked by rivalry, grievance, reputation as a thief and "saw near the store" memories, never by who did it. The court alone knows the truth, through a higher chance of conviction for the guilty. |
| Do accusations create records and consequences? | Yes. A conviction brings a fine (half to the victim, half to the lord), the thief flag, lost standing and a grievance. Being cleared costs the accuser standing and leaves a grievance against them, while the accuser's suspicion lingers. |
| Is it plausible? | Not yet. The suspect was the real thief in only 8 of 100 robberies. 27 of 31 accusations named an innocent person, and the court convicted 8 of those 27 (and 3 of the 4 guilty). Thieves go unseen ("Nobody sees"), so a victim usually has nothing but old enmity to go on. In the check, false accusation runs at 2.2 per 1,000 person-years, just above the "rare" band. Whether that is too high is a historical question; the band should not be moved to make it pass. |
| Affairs | After the truth-leak fix, all 18 suspicion and gossip situations about affairs in these runs named someone with no affair at the time. Real affairs left too few signs, while false signs (a distrustful spouse, two fond married people seen together) do the work. |

What follows for the village: thefts should sometimes leave traces that point at the real thief (seen near the
store, goods found, a careless sale), so that suspicion is evidence-weighted rather than enmity-weighted. A real
affair should be noticed more often than an imagined one.

## Catalogue

### Survival and everyday life

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Go hungry when food runs out (world process) | common | 5/5 | 5/5 | 560.186 | 12 |  |  | 50.2% | 40.4% | 35.4% | 32.7% (12) |  |
| Forage for wild food | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Hunt or snare game | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Fish | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Gather firewood and fuel | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Beg, borrow or barter | common | 5/5 | 5/5 | 138.385 | 12 | 40066 (1474) | 32.3% | 72.4% | 56.5% | 59.6% | 52.0% (12) |  |
| Steal food from need | occasional | 5/5 | 5/5 | 16.493 | 12 | 19786 (1460) | 7.8% | 85.9% | 83.6% | 67.4% | 56.3% (12) |  |
| Sleep rough or seek hospitality | common | 5/5 | 5/5 | 37.545 | 12 | 11466 (894) | 30.6% | 60.1% | 51.5% | 35.9% | 43.0% (12) |  |
| Get sick, injured or exhausted (world process) | common | 4/5 | 3/5 | 14.556 | 12 |  |  | 61.3% | 59.4% | 37.6% | 0.4% (3) |  |

### Work and making a living

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Work the fields, tend animals (world process) | common | 5/5 | 5/5 | 322.77 | 12 |  |  | 70.5% | 49.6% | 41.4% | 26.5% (12) |  |
| Practise a craft (smith, miller) | occasional | 5/5 | 0/5 | 10.692 | 12 |  |  | 5.7% | 4.7% | 5.5% | 3.8% (8) |  |
| Become an apprentice | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Hire yourself out, work for others | common | 5/5 | 5/5 | 64.655 | 12 | 22586 (1781) | 26.8% | 40.7% | 32.7% | 24.4% | 29.2% (12) |  |
| Make and sell goods | common | 5/5 | 5/5 | 35.939 | 12 | 14245 (1795) | 23.6% | 56.6% | 49.4% | 34.3% | 42.1% (12) |  |
| Change occupation | occasional | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Fail, lose work or fall into debt | common | 5/5 | 5/5 | 176.262 | 12 |  |  | 43.0% | 33.8% | 28.4% | 34.7% (12) |  |

### Crime

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rob travellers | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Steal for gain, greed or spite (not from hunger) | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Steal livestock | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Trespass or poach | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Cheat someone (dodge a debt, withhold dues) | occasional | 5/5 | 5/5 | 30.053 | 12 | 11930 (1315) | 23.5% | 17.4% | 12.6% | 9.7% | 13.1% (12) |  |
| Damage property | rare | 2/5 | 2/5 | 15.037 | 12 | 1749 (759) | 80.3% | 73.5% | 58.3% | 61.1% | 69.8% (12) | rate 15.04/1000 py outside the rare band 0.01-2.0 |
| Conceal evidence or a crime | rare | 5/5 | 5/5 | 0.492 | 4 | 0 (0) |  | 50.0% | 50.0% | 23.9% | 28.3% (4) |  |
| Assault someone | rare | 5/5 | 3/5 | 1.124 | 12 | 0 (0) |  | 31.4% | 21.9% | 29.5% | 3.8% (3) |  |
| Seriously injure someone by violence | rare | 4/5 | 0/5 | 0.021 | 2 |  |  | 50.0% | 50.0% | 50.0% | 0.0% (0) |  |
| Attempt to kill someone | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Kill someone | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Be suspected, accused and punished | occasional | 5/5 | 5/5 | 28.266 | 12 | 1057 (494) | 33.2% | 73.6% | 58.7% | 58.6% | 66.0% (12) |  |
| Help someone escape justice | rare | 5/5 | 3/5 | 0.31 | 11 | 119 (60) | 24.4% | 86.2% | 65.5% | 82.8% | 48.3% (7) |  |

### Fight and defend yourself

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Threaten or intimidate | common | 5/5 | 5/5 | 29.967 | 12 | 6852 (1138) | 40.9% | 54.0% | 32.6% | 35.9% | 42.3% (12) |  |
| Fight over an insult | common | 5/5 | 5/5 | 43.913 | 12 | 9256 (1702) | 44.3% | 60.7% | 35.5% | 43.0% | 55.0% (12) |  |
| Defend family or property | occasional | 5/5 | 2/5 | 2.74 | 12 | 638 (218) | 40.1% | 48.4% | 38.7% | 36.7% | 16.4% (11) |  |
| Feud and take revenge | occasional | 3/5 | 5/5 | 43.121 | 12 | 12785 (1702) | 31.5% | 72.7% | 52.5% | 56.2% | 66.5% (12) |  |
| Form a gang or band | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Join a military force, fight in battle | occasional | 5/5 | 5/5 | 1.638 | 12 | 186 (150) | 62.4% | 69.3% | 66.0% | 62.1% | 47.1% (9) |  |
| Desert, dodge service or surrender | rare | 5/5 | 5/5 | 0.203 | 6 | 98 (51) | 19.4% | 36.8% | 36.8% | 36.8% | 36.8% (5) |  |

### Build or destroy relationships

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Make friends and enemies | common | 3/5 | 3/5 | 223.268 | 12 | 45804 (2418) | 45.5% | 26.0% | 4.7% | 20.0% | 3.9% (12) |  |
| Court someone | common | 2/5 | 3/5 | 2.472 | 12 | 464 (294) | 49.8% | 80.5% | 72.7% | 77.1% | 29.9% (11) | rate 2.47/1000 py outside the common band 5.0-5000.0 |
| Marry or refuse marriage | common | 5/5 | 3/5 | 17.103 | 12 | 2946 (970) | 46.8% | 57.9% | 53.6% | 55.8% | 18.6% (12) |  |
| Have children (world process) | common | 4/5 | 3/5 | 20.827 | 12 |  |  | 66.8% | 51.0% | 59.2% | 0.0% (0) |  |
| Abandon a spouse | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Adopt or foster children | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Reconcile | occasional | 5/5 | 3/5 | 7.92 | 12 | 16920 (1707) | 4.4% | 22.2% | 7.8% | 15.7% | 16.5% (12) |  |
| Betray someone | rare | 5/5 | 5/5 | 1.488 | 12 | 481 (282) | 28.9% | 75.5% | 52.5% | 59.7% | 64.7% (12) |  |
| Care for a sick child or an old relative | occasional | 5/5 | 4/5 | 16.578 | 12 | 3031 (587) | 51.1% | 43.3% | 15.6% | 24.3% | 21.7% (12) |  |

### Community life

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Visit markets and fairs | occasional | 4/5 | 3/5 | 5.105 | 12 | 0 (0) |  | 96.6% | 90.8% | 93.1% | 0.0% (0) |  |
| Gossip and spread rumours | occasional | 5/5 | 3/5 | 2.312 | 12 | 1868 (790) | 11.6% | 25.9% | 8.3% | 20.8% | 15.7% (11) |  |
| Worship (church, prayer) | common | 3/5 | 3/5 | 15.455 | 12 | 7213 (2043) | 20.0% | 26.1% | 11.4% | 18.8% | 4.9% (12) |  |
| Take part in the church's life (holy days, alms, tithe, pilgrimage, the priest's counsel) | occasional | 2/5 | 2/5 | 0.021 | 2 | 0 (0) |  | 100.0% | 100.0% | 100.0% | 100.0% (2) | rate 0.02/1000 py outside the occasional band 0.2-50.0 |
| Join communal festivals and feasts | common | 3/5 | 2/5 | 336.694 | 12 | 31475 (2395) | 36.6% | 12.2% | 2.0% | 9.2% | 0.4% (12) |  |
| Witness disputes and events | rare | 5/5 | 2/5 | 0.792 | 12 |  |  | 23.0% | 5.4% | 23.0% | 12.2% (7) |  |
| Ask for help, offer hospitality | common | 5/5 | 5/5 | 91.208 | 12 | 26151 (2401) | 32.6% | 53.0% | 41.3% | 42.0% | 33.7% (12) |  |
| Hold a reputation: what particular others believe about you (per observer, not one score) | occasional | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Become known beyond those who met you (how widely a reputation travels) | occasional | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Be thought reliable or unreliable by others | occasional | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Be known for wrongdoing (thief, killer, fugitive) | rare | 5/5 | 5/5 | 1.605 | 11 |  |  | 74.0% | 50.7% | 62.0% | 68.0% (11) |  |
| Join a guild or association | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |

### Experience the unexpected

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Be recognised far from home by someone who knows your past | rare | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Survive a famine or epidemic (world process) | occasional | 4/5 | 4/5 | 2.654 | 12 |  |  | 92.3% | 92.3% | 81.0% | 0.0% (0) |  |
| Lose a parent, spouse or child | common | 5/5 | 3/5 | 42.425 | 12 |  |  | 10.2% | 8.7% | 9.5% | 6.0% (12) |  |
| Be falsely accused | rare | 2/5 | 0/5 | 2.205 | 12 | 707 (314) | 36.2% | 94.7% | 76.2% | 82.0% | 82.0% (12) | rate 2.20/1000 py outside the rare band 0.01-2.0 |
| Discover a secret | rare | 2/5 | 5/5 | 2.526 | 12 |  |  | 68.6% | 40.3% | 58.9% | 48.3% (12) | rate 2.53/1000 py outside the rare band 0.01-2.0 |
| Be caught in a war | occasional | 5/5 | 3/5 | 20.924 | 12 |  |  | 5.4% | 4.3% | 3.5% | 3.1% (7) |  |
| Witness a major historical event | rare | 2/5 | 2/5 | 6.389 | 12 |  |  | 67.0% | 67.0% | 45.2% | 2.5% (5) | rate 6.39/1000 py outside the rare band 0.01-2.0 |
| Have a chance change your life | rare | 2/5 | 2/5 | 25.858 | 12 | 439 (245) | 44.0% | 57.0% | 56.2% | 50.2% | 54.8% (12) | rate 25.86/1000 py outside the rare band 0.01-2.0 |

### Travel and migrate

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Visit another settlement | common | 5/5 | 5/5 | 72.467 | 12 | 0 (0) |  | 74.7% | 58.0% | 57.5% | 52.9% (12) |  |
| Run away from home or a master | rare | 5/5 | 5/5 | 1.53 | 12 | 1629 (589) | 8.8% | 87.4% | 40.6% | 80.4% | 43.4% (11) |  |
| Seek work elsewhere | occasional | 5/5 | 5/5 | 28.319 | 12 | 18234 (1434) | 14.5% | 88.8% | 56.6% | 81.7% | 70.6% (12) |  |
| Become a travelling merchant or carter | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Flee a feud, an accusation or an army | rare | 5/5 | 5/5 | 1.017 | 11 | 1315 (514) | 7.2% | 74.7% | 37.9% | 67.4% | 65.3% (11) |  |
| Come home again | occasional | 5/5 | 5/5 | 37.844 | 12 |  |  | 51.2% | 51.2% | 41.7% | 48.6% (12) |  |

### Pursue status and power

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Seek a patron, enter a lord's service | occasional | 5/5 | 3/5 | 0.867 | 11 | 132 (99) | 61.4% | 43.2% | 37.0% | 32.1% | 17.3% (7) |  |
| Petition a lord | occasional | 5/5 | 4/5 | 5.127 | 12 | 1964 (769) | 24.4% | 59.7% | 45.7% | 51.6% | 29.6% (12) |  |
| Acquire land or property | occasional | 5/5 | 5/5 | 20.26 | 12 | 2663 (1162) | 67.9% | 74.8% | 60.2% | 59.2% | 69.9% (12) |  |
| Challenge an inheritance | rare | 5/5 | 0/5 | 0.268 | 10 |  |  | 68.0% | 40.0% | 36.0% | 40.0% (7) |  |
| Become a local official (reeve, juror) | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Resist or rebel against a lord | rare | 2/5 | 5/5 | 2.173 | 11 | 2140 (489) | 9.5% | 82.3% | 56.7% | 64.0% | 71.4% (11) | rate 2.17/1000 py outside the rare band 0.01-2.0 |
| Change allegiance | rare | 5/5 | 5/5 | 0.985 | 12 | 325 (205) | 28.3% | 83.7% | 64.1% | 64.1% | 83.7% (12) |  |

### Learn and change

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Acquire skill through practice | occasional | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Instruct someone (teach a skill) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Practise a trade on your own account | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Turn to or away from religion | occasional | 5/5 | 3/5 | 15.455 | 12 | 7213 (2043) | 20.0% | 26.1% | 11.4% | 18.8% | 4.9% (12) |  |
| Become bitter, bold, forgiving (personality change) (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  |  |  | no record of its own; measured by personality:coherence |
| Change habits after a loss or trauma | occasional | 3/5 | 2/5 | 35.34 | 12 | 13208 (1573) | 25.0% | 4.2% | 3.4% | 3.8% | 1.8% (12) |  |

### Knowledge and belief

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Hear news, from a witness, a traveller or gossip | common | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Misread what was seen or heard (half a conversation, a gesture taken as an insult) | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Lie or deceive to protect yourself or move someone | occasional | 5/5 | 3/5 | 8.872 | 12 | 1898 (1010) | 43.6% | 5.8% | 3.9% | 2.2% | 2.5% (4) |  |
| Pass on a story changed (exaggerated, misattributed, half remembered) (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  |  |  | no record of its own; measured by belief:rumour |
| Hear two trusted accounts that disagree (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  |  |  | no record of its own; measured by belief:interpretation |
| Read an omen into misfortune (superstition) | rare | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Trust past experience too far (it worked before, it will again) | occasional | 0/5 | 0/5 | 0.0 | 0 |  |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | matched on text only; nothing in the pack names it |
| Act on news that was true once and is not now |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  |  |  | no record of its own; measured by belief:persistence |

### Carried know-how

| Capability | Expected | Village | Baseline | Per 1,000 py | Runs | Offered (people) | Taken per offer | Caused | Reach others | Lasts 1y+ | Emergent (runs) | Why not further |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bring a technique to a place that lacked it (a skilled newcomer) | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Learn a technique from a person, by watching, or from a text or example | occasional | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| Refuse to teach (keep a trade's secrets) | rare | 0/5 | 0/5 | 0.0 | 0 | 0 (0) |  | 0.0% | 0.0% | 0.0% | 0.0% (0) | nothing in the pack offers it |
| A place loses a technique when its last holder dies or leaves (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  |  |  | no record of its own; measured by culture:* |
| Knowledge outlives its holder (an apprentice, written instructions, a working tool) (world process) |  | measured elsewhere | measured elsewhere |  |  |  |  |  |  |  |  | no record of its own; measured by culture:* |

## Acceptance scenarios

Could an NPC, with no player, live each of these? Possible only when every capability it needs is available and causal. None is scripted.

| Row | Village | Baseline |
| --- | --- | --- |
| `scenario:second_son` WARN | 7 of 13 capabilities it needs are available and causal: missing murder (0/5), reputation (0/5), forage (0/5), hunt (0/5), rob_travellers (0/5), renown (0/5) | WARN: 5 of 13 capabilities it needs are available and causal: missing inheritance_dispute (0/5), murder (0/5), reputation (0/5), forage (0/5), hunt (0/5), rob_travellers (0/5), bereavement (3/5), renown (0/5) |
| `scenario:independent_woman` WARN | 6 of 7 capabilities it needs are available and causal: missing reputation (0/5) | WARN: 5 of 7 capabilities it needs are available and causal: missing marry (3/5), reputation (0/5) |
| `scenario:ruined_merchant` WARN | 5 of 7 capabilities it needs are available and causal: missing merchant (0/5), theft_gain (0/5) | WARN: 4 of 7 capabilities it needs are available and causal: missing merchant (0/5), market (3/5), theft_gain (0/5) |
| `scenario:injured_farmer` PASS | 7 of 7 capabilities it needs are available and causal | WARN: 6 of 7 capabilities it needs are available and causal: missing sickness_injury (3/5) |
| `scenario:runaway_apprentice` WARN | 5 of 8 capabilities it needs are available and causal: missing apprentice (0/5), practise_skill (0/5), independent_practice (0/5) | WARN: 4 of 8 capabilities it needs are available and causal: missing apprentice (0/5), practise_skill (0/5), independent_practice (0/5), craft (0/5) |
| `scenario:wrongly_accused` WARN | 8 of 11 capabilities it needs are available and causal: missing trustworthiness (0/5), renown (0/5), recognised (0/5) | WARN: 7 of 11 capabilities it needs are available and causal: missing false_accusation (0/5), trustworthiness (0/5), renown (0/5), recognised (0/5) |
| `scenario:lost_miller` WARN | 4 of 8 capabilities it needs are available and causal: missing carry_technique (0/5), learn_technique (0/5), apprentice (0/5), teach (0/5) | WARN: 2 of 8 capabilities it needs are available and causal: missing craft (0/5), bereavement (3/5), carry_technique (0/5), learn_technique (0/5), apprentice (0/5), teach (0/5) |

## Capability interactions

For each A, does B follow more often than for a matched resident without A, and is it linked by causes? Shown = lift 1.5+ and 20%+ linked. These are associations; the paired counterfactuals below are the causal test.

| Row | Village | Baseline |
| --- | --- | --- |
| `interaction:hunger_theft` WARN | weak: B follows A in 6.9% of 15791 cases vs 2.0% for matched controls (lift 3.48); 12% of A-then-B pairs are linked by causes | WARN: weak: B follows A in 2.2% of 15244 cases vs 0.5% for matched controls (lift 4.75); 6% of A-then-B pairs are linked by causes |
| `interaction:grievance_retaliation` PASS | shown: B follows A in 60.6% of 3341 cases vs 20.6% for matched controls (lift 2.94); 39% of A-then-B pairs are linked by causes | PASS: shown: B follows A in 55.0% of 2869 cases vs 12.5% for matched controls (lift 4.38); 43% of A-then-B pairs are linked by causes |
| `interaction:injury_household` WARN | not shown: B follows A in 62.5% of 8 cases vs 75.0% for matched controls (lift 0.83); 0% of A-then-B pairs are linked by causes | WARN: not shown: B follows A in 60.0% of 5 cases vs 100.0% for matched controls (lift 0.60); 0% of A-then-B pairs are linked by causes |
| `interaction:marriage_inheritance` WARN | weak: B follows A in 11.0% of 851 cases vs 8.8% for matched controls (lift 1.25); 32% of A-then-B pairs are linked by causes | WARN: not testable: B never happens (735 A, 0 B records) |
| `interaction:murder_witness` WARN | not testable: A never happens (0 A, 55 B records) | WARN: not testable: A never happens (0 A, 7 B records) |
| `interaction:reputation_encounter` WARN | weak: B follows A in 12.8% of 86 cases vs 9.3% for matched controls (lift 1.38); 9% of A-then-B pairs are linked by causes | WARN: weak: B follows A in 14.0% of 57 cases vs 7.0% for matched controls (lift 2.00); 0% of A-then-B pairs are linked by causes |
| `interaction:apprenticeship_practice` WARN | not testable: A never happens (0 A, 0 B records) | WARN: not testable: A never happens (0 A, 0 B records) |
| `interaction:shortage_wealth` PASS | 56709 choices in hunger, lean times or debt: the lowest and highest third by standing choose differently by 0.32 (total variation; 0 = identical). Poorest most often: hunger_alone|endure 5396, hunger|borrow 2918, hunger|endure 1847; richest: hunger_alone|endure 3602, lean_times|go_without 2837, hunger|borrow 2531 | PASS: 36900 choices in hunger, lean times or debt: the lowest and highest third by standing choose differently by 0.44 (total variation; 0 = identical). Poorest most often: hunger_alone|endure 3043, lean_times|go_without 1721, debt_due|avoid_creditor 1315; richest: lean_times|go_without 5082, lean_times|take_in_spinning 1890, hunger_alone|endure 1792 |

## Knowledge, belief and typed causes

People act on what they believe, not what is true.

| Row | Village | Baseline |
| --- | --- | --- |
| `belief:interpretation` PASS | 251 of 552 pieces of news heard by 2+ people are held in 2+ versions; 173 of 6548 events remembered by 2+ people are remembered as true by one and untrue by another; 1302 untrue memories at the end | PASS: 290 of 566 pieces of news heard by 2+ people are held in 2+ versions; 253 of 7732 events remembered by 2+ people are remembered as true by one and untrue by another; 3533 untrue memories at the end |
| `belief:rumour` PASS | 711 of 30212 beliefs passed on by word of mouth differ from the teller's version; 6375 of 30831 beliefs held are false | PASS: 1421 of 51633 beliefs passed on by word of mouth differ from the teller's version; 11002 of 52261 beliefs held are false |
| `belief:false_accusation` PASS | 182 of 256 accusations (suspicion, robbery, gossip) name someone with no recorded wrong against the accuser's household; 165 of those lead to a later record about the accused | PASS: 5 of 5 accusations (suspicion, robbery, gossip) name someone with no recorded wrong against the accuser's household; 4 of those lead to a later record about the accused |
| `belief:persistence` PASS | choices read a false belief 768 times and an untrue memory 0 times (situation detection: 21315 / 0); 10271 false-belief reads came while someone in the same household held the true version | WARN: choices read a false belief 0 times and an untrue memory 0 times (situation detection: 52190 / 0); 33660 false-belief reads came while someone in the same household held the true version |
| `belief:truth_blind` PASS | no decision or detection reads another person's secret | FAIL: 3901713 reads of another person's secret while detecting or deciding: t.secret:affair|detect 3901713 |
| `belief:other_state` INFO | 764652 reads of another person's or household's state while detecting or deciding: th.surplus|detect 641916, t.health|detect 120209, t.standing|decide 1069, t.is_head|detect 804, th.land|decide 231, t.flag:talked_about|decide 231, th.land|detect 192 | INFO: 618053 reads of another person's or household's state while detecting or deciding: th.surplus|detect 335577, t.health|detect 279957, t.standing|decide 1296, th.land|decide 1223 |
| `belief:theft_knowledge` WARN | 529 of 1541 thefts cite a cause record that put the thief together with the victim's household (a visit, work, kinship, a meeting) before the theft | WARN: 13 of 485 thefts cite a cause record that put the thief together with the victim's household (a visit, work, kinship, a meeting) before the theft |
| `causes:typed` WARN | 0 of 357832 cause links (0%) say what kind of cause they are | WARN: 0 of 134597 cause links (0%) say what kind of cause they are |

Truth-blind acceptance probe (`wiring:truth_blind`): village **PASS** {"lovers": ["gen:ashford:1", "gen:ashford:43"], "months": 36, "signs_switched_off": true, "found_out": 0, "example": ""}; baseline **FAIL** {"lovers": ["gen:ashford:1", "gen:ashford:43"], "months": 36, "signs_switched_off": false, "found_out": 38, "example": "Saewulf the cottar has noticed something about Godwyn Osgod's daughter. Saewulf the cottar drops a word to Godwyn Osgod's daughter's family."}

## Results: the 100-person cohort

Counts of people across 12 runs; descriptions of behaviour, not scores.

| Row | Village | Baseline |
| --- | --- | --- |
| `society:cohort` INFO | 624 residents aged 16+ picked when each run starts (of 624 eligible), followed 11675 person-years (18.7 each): 505 died (median of run medians 63 years old), 119 left the village (counted from leaving), 0 present at the end | INFO: 624 residents aged 16+ picked when each run starts (of 624 eligible), followed 13718 person-years (22.0 each): 546 died (median of run medians 64 years old), 78 left the village (counted from leaving), 0 present at the end |
| `society:left_household` INFO | 106 of 624 (17%) left the household they started in; of the 518 without it, 267 were observed under 20 years | INFO: 52 of 624 (8%) left the household they started in; of the 572 without it, 266 were observed under 20 years |
| `society:left_village` INFO | 148 of 624 (24%) left the village (migrated, ran away, joined a retinue, fled); of the 476 without it, 215 were observed under 20 years | INFO: 78 of 624 (12%) left the village (migrated, ran away, joined a retinue, fled); of the 546 without it, 219 were observed under 20 years |
| `society:changed_occupation` INFO | 54 of 624 (9%) held two or more occupations; of the 570 without it, 318 were observed under 20 years | INFO: 58 of 624 (9%) held two or more occupations; of the 566 without it, 267 were observed under 20 years |
| `society:lasting_relationship` INFO | 615 of 624 (99%) married or kept a close bond (affection 0.5+); of the 9 without it, 9 were observed under 20 years | INFO: 608 of 624 (97%) married or kept a close bond (affection 0.5+); of the 16 without it, 16 were observed under 20 years |
| `society:local_law` INFO | 262 of 624 (42%) broke local law (theft, damage, violence, poaching, dues withheld, summons dodged); of the 362 without it, 227 were observed under 20 years | INFO: 128 of 624 (21%) broke local law (theft, damage, violence, poaching, dues withheld, summons dodged); of the 496 without it, 237 were observed under 20 years |
| `society:obligation` INFO | 337 of 624 (54%) breached an obligation (dues, debts, service, a master); of the 287 without it, 170 were observed under 20 years | INFO: 217 of 624 (35%) breached an obligation (dues, debts, service, a master); of the 407 without it, 196 were observed under 20 years |
| `society:condemned` INFO | 191 of 624 (31%) did something the community condemns (affair, slander, spreading gossip, insult); of the 433 without it, 263 were observed under 20 years | INFO: 286 of 624 (46%) did something the community condemns (affair, slander, spreading gossip, insult); of the 338 without it, 161 were observed under 20 years |
| `society:harm` INFO | 335 of 624 (54%) harmed someone (theft, damage, violence, slander, revenge, seizing goods); of the 289 without it, 186 were observed under 20 years | INFO: 327 of 624 (52%) harmed someone (theft, damage, violence, slander, revenge, seizing goods); of the 297 without it, 142 were observed under 20 years |
| `society:defiance` INFO | 171 of 624 (27%) acted with independence or defiance (left, resisted, refused a match, asked freedom); of the 453 without it, 219 were observed under 20 years | INFO: 143 of 624 (23%) acted with independence or defiance (left, resisted, refused a match, asked freedom); of the 481 without it, 218 were observed under 20 years |
| `society:victim_local_law` INFO | 249 of 624 (40%) were the victim of someone breaking local law; of the 375 without it, 238 were observed under 20 years | INFO: 131 of 624 (21%) were the victim of someone breaking local law; of the 493 without it, 255 were observed under 20 years |
| `society:victim_harm` INFO | 352 of 624 (56%) were harmed by someone; of the 272 without it, 180 were observed under 20 years | INFO: 312 of 624 (50%) were harmed by someone; of the 312 without it, 165 were observed under 20 years |
| `society:indebted` INFO | 290 of 624 (46%) borrowed or worked off a debt; of the 334 without it, 203 were observed under 20 years | INFO: 134 of 624 (21%) borrowed or worked off a debt; of the 490 without it, 213 were observed under 20 years |
| `society:social_mobility` INFO | 320 of 624 (51%) rose or fell in standing by 0.15+ (economic and social position, not reputation); of the 304 without it, 212 were observed under 20 years | INFO: 176 of 624 (28%) rose or fell in standing by 0.15+ (economic and social position, not reputation); of the 448 without it, 227 were observed under 20 years |
| `society:enemy` INFO | 349 of 624 (56%) made an enemy (rivalry 0.4+); of the 275 without it, 181 were observed under 20 years | INFO: 323 of 624 (52%) made an enemy (rivalry 0.4+); of the 301 without it, 149 were observed under 20 years |
| `society:reconciled` INFO | 140 of 624 (22%) reconciled with someone; of the 484 without it, 270 were observed under 20 years | INFO: 272 of 624 (44%) reconciled with someone; of the 352 without it, 187 were observed under 20 years |
| `society:personality_change` INFO | 388 of 624 (62%) changed in personality (summed drift 0.3+); of the 236 without it, 183 were observed under 20 years | INFO: 3 of 624 (0%) changed in personality (summed drift 0.3+); of the 621 without it, 275 were observed under 20 years |
| `society:skill_growth` WARN | 0 of 624 (0%) grew in skill through practice; of the 624 without it, 334 were observed under 20 years | WARN: 0 of 624 (0%) grew in skill through practice; of the 624 without it, 277 were observed under 20 years |
| `society:multi_year_story` INFO | 209 of 624 (33%) hold one causal chain of 3+ years through 3+ kinds of record; of the 415 without it, 242 were observed under 20 years | INFO: 80 of 624 (13%) hold one causal chain of 3+ years through 3+ kinds of record; of the 544 without it, 264 were observed under 20 years |

## Targeted tests

Record scenario, seeds [1, 2, 3], 3 instances per seed, 120 months compared. Divergence = share of a person's records in the 10 years after that differ between the two runs. Accepted = shown, a causal link is present, and half or more of the linked consequences vanish without the event. For the injury test the event exists only in the changed run, so 'vanished' asks whether its linked records are absent from the factual run, which ordinary monthly records rarely are: read the divergence there.

### Village (dc6a056)

| Test | Verdict | Instances | Touched diverge | Others diverge | Touched more | Linked consequences vanished | Accepted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| A marriage happens versus it does not | shown | 9 | 0.77 | 0.55 | 100% | 92% of 366 | yes |
| A farmer is badly hurt versus stays healthy | shown | 9 | 0.39 | 0.22 | 78% | 0% of 25 | no |
| A household is robbed versus not | shown | 9 | 0.59 | 0.46 | 89% | 70% of 123 | yes |
| Someone who suspects a wrong acts on it versus keeps quiet | weak | 7 | 0.03 | 0.01 | 57% | 16% of 43 | no |
| A person forms a grievance versus does not | not shown | 9 | 0.00 | 0.00 | 33% | no linked records | no |
| A neighbourly act of friendship happens versus it does not | not shown | 9 | 0.00 | 0.00 | 22% | 60% of 5 | no |
| A person turns to prayer or the church versus does not | not shown | 9 | 0.00 | 0.00 | 11% | 0% of 9 | no |
| A person joins in at a feast versus keeps apart | not shown | 9 | 0.00 | 0.00 | 0% | no linked records | no |

Forced opportunities: none needed, every action the pack offers happened naturally.

### Baseline (0e46e20)

| Test | Verdict | Instances | Touched diverge | Others diverge | Touched more | Linked consequences vanished | Accepted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| A marriage happens versus it does not | weak | 9 | 0.53 | 0.33 | 67% | no linked records | no |
| A farmer is badly hurt versus stays healthy | not shown | 8 | 0.00 | 0.00 | 0% | no linked records | no |
| A household is robbed versus not | weak | 9 | 0.01 | 0.00 | 56% | 24% of 29 | no |
| Someone who suspects a wrong acts on it versus keeps quiet | shown | 1 | 0.25 | 0.14 | 100% | 100% of 5 | yes |
| A person forms a grievance versus does not | weak | 9 | 0.01 | 0.00 | 44% | no linked records | no |
| A neighbourly act of friendship happens versus it does not | not shown | 9 | 0.00 | 0.00 | 11% | no linked records | no |
| A person turns to prayer or the church versus does not | weak | 9 | 0.03 | 0.00 | 56% | no linked records | no |
| A person joins in at a feast versus keeps apart | not testable | 0 | | | | | no |

Forced opportunities: none needed, every action the pack offers happened naturally.

## Order of work

Revised after the second review (2026-12-20 15:18). The aim is to make existing activity matter before adding
more of it.

0. **Truth-blind decision-making (hard failure, first).** Acceptance test, `wiring:truth_blind` probe: an affair
   nobody has witnessed, heard about or can infer is planted and run for three years with the village's signs
   switched off; nobody may suspect or gossip about it. The baseline fails (38 situations find the lovers); the
   village's dc6a056 passes (0, and 5 with signs on, so the test is not vacuous). `belief:truth_blind` must also
   read 0 secret reads in detection and choice.
1. **Consequences of existing life events,** starting with **marriage as the first end-to-end case**: its
   counterfactual shows it changes lives, and no record explains how. Acceptance test (capcheck's "Accepted"
   column): the counterfactual is shown, a causal link is present, and at least half of the linked consequences
   vanish when the event is removed. Then children, bereavement, faith, markets, festivals, crafts, friendships.
2. **Reputation, rumour and violence** on the corrected knowledge system: per-observer beliefs, transmission,
   misinterpretation, deception, accusation, evidence, then violence. Murder waits for witnesses, evidence,
   reputation and accusation; it is not built first just because it is the most obvious gap.
3. **Skills and livelihoods, starting with carried know-how:** techniques held by people (knowledge,
   proficiency, access), transmission only through people, texts or examples, then apprenticeship, instruction,
   practice, skill growth and occupational change; then knowledge-dependent theft and trust in particular sources
   (whether a claim was true, whether the source had grounds, whether they were honest, and whether the listener
   can judge any of it). Lineage follow and the known-map fog are viewer features. Disease stays out of this milestone.
4. **Regional livelihoods and institutions:** woodland, travel, merchants, outlaws, guilds, reeves, formal
   authority.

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
