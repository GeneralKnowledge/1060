# People capabilities

What a person in the village world can attempt, and whether the simulation lets them do it on their own.

The world is built from what people can do, not from the stories we want to see. A robbery, a flight to the forest
or a ruined merchant is never scripted: it happens when someone wants it, the world gives them the chance, the
simulation decides the outcome, and the outcome changes what happens later. A player who takes over a character
(a later stage, not built) gets exactly the same capabilities as everyone else, with no extra knowledge and no
special rules. So every capability is tested first without a player.

## The five requirements

A capability is complete only when all five hold for an NPC with no player:

| Requirement | Question | How the check measures it today |
| --- | --- | --- |
| Intention | Can someone want it? | A pack situation offers it as a choice (or a world process does it to people) |
| Opportunity | Does the world give the chance? | The situation arises in real runs |
| Resolution | Does the simulation decide what happens? | The action is chosen and an outcome record is written |
| Consequences | Does it change the world? | A later record names it as a cause (within 6 cause links) |
| Continuation | Do others react, and does it last? | Those later records involve other people, and some come a year or more on |

Each capability gets three tests:

1. **NPC test**: it happens in the 12 standard runs (4 scenarios x 3 seeds, 1060-1100) with no player.
2. **Consequence-propagation test**: what it causes reaches other people and lasts at least a year.
3. **Player-action test**: the same capability chosen through a takeover interface resolves the same way. **Not built**:
   there is no takeover interface yet, by design (catalogue and audit first).

## Levels

| Level | Meaning |
| --- | --- |
| 0 missing | Nothing in the pack offers it and no record ever shows it |
| 1 offered, never happens | A situation offers the action but nobody ever does it |
| 2 happens | People do it, but nothing later is caused by it |
| 3 has consequences | Later records name it as a cause |
| 4 propagates | Its consequences reach other people and last a year or more (complete for NPCs) |

"Reached others" counts only consequences linked by cause records. A capability that changes a relationship value
which later changes someone else's choice, with no record naming it, is not counted; that is a limit of the measure,
and the reason the integration ladder in [feature-integration.md](feature-integration.md) also exists.

The catalogue is data: `history_engine/people/data/checks/capabilities.toml` (capabilities, record matchers,
scenarios). The audit is part of the permanent feature check:

```
python -m history_engine.people.featurecheck --allow featurecheck_known.txt   # sections "Capability catalogue",
                                                                              # "Acceptance scenarios", "The 100-person experiment"
```

Capability rows are WARN until they propagate, never FAIL, so the catalogue does not break the regression gate;
a capability that drops a level shows up as worse in `--compare`.

## Audit, 2026-12-20

Both columns use the same check (`check_sha` 51d56a77eaf0, xoya1a cdc93bc), the same 12 configurations and the same
seeds. "Village now" is the Working Village branch dywnt2 at 514823c; "Baseline" is the frozen PR 67 code 0e46e20
(`sim_sha` 1ab4b4733da0). Thresholds: "has consequences" when 5%+ of a capability's records cause a later record;
"propagates" when, in addition, 2%+ reach other people and 2%+ last a year or more (design values, not fitted).

| Level | Village now | Baseline |
| --- | ---: | ---: |
| 4 propagates (complete for NPCs) | 39 | 36 |
| 3 has consequences | 3 | 4 |
| 2 happens, leads nowhere | 11 | 11 |
| 1 offered, never happens | 1 | 2 |
| 0 missing | 16 | 17 |
| measured elsewhere (personality) | 1 | 1 |

What the audit says, in short:

- **Survival, debt, work on the land and hired work are complete.** Hunger, borrowing, theft from hunger, debt,
  illness and labour all cause later records that reach other households and last. The injured-farmer scenario is
  fully possible for an NPC.
- **Sixteen capabilities do not exist at all:** forage/hunt/fish, apprenticeship, changing occupation by choice,
  robbing travellers, trespass and poaching, assault and murder, gangs, abandoning a spouse, fostering, guilds,
  becoming a reeve or juror, travelling merchant, learning a trade, practising a skill, teaching, reputation as
  something people hold. Every acceptance scenario except the injured farmer needs at least one of them.
- **Eleven happen but lead nowhere.** Marriage (842 records, none ever cited as a cause), market visits (262, none),
  faith (1,590, none), festivals (31k, 0.3%), bereavement and changed habits after loss (about 1%), children (0.9%),
  war reaching the village (4.4%), crafts (3.6%), cheating (4.0%), friendships and enmities (3.7%). These are the
  cheapest wins: the record exists, only the consequence is missing.
- **Theft only ever happens from hunger.** "Steal food" and "steal food, livestock or money" match the same 1,555
  records: nobody steals for gain, revenge or greed.
- **False accusation is offered but never happens.**
- One measure moved down on the village branch: friendships and enmities now lead to a later record 3.7% of the
  time (baseline 5%+), so "has consequences" fell to "happens".

The table counts consequences linked by a cause record. A friendship that changes a later choice through the
relationship value, without any record naming it, is not counted here; the integration ladder in
[feature-integration.md](feature-integration.md) measures that route.

## Catalogue

### Survival and everyday life

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forage, hunt, fish, gather wood | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Go hungry when food runs out (world process) | 4 propagates | 4 propagates | 40054 | 1987 | 46.3% | 38.3% | 32.9% |
| Steal food when desperate | 4 propagates | 4 propagates | 1555 | 375 | 33.6% | 23.2% | 17.9% |
| Beg, borrow or barter | 4 propagates | 4 propagates | 10136 | 985 | 51.4% | 35.8% | 41.8% |
| Sleep rough or seek hospitality | 4 propagates | 4 propagates | 2557 | 520 | 74.8% | 67.4% | 53.0% |
| Get sick, injured or exhausted (world process) | 4 propagates | 4 propagates | 987 | 941 | 75.7% | 73.3% | 42.1% |

### Work and making a living

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Work the fields, tend animals (world process) | 4 propagates | 4 propagates | 16915 | 1859 | 65.4% | 53.7% | 43.0% |
| Practise a craft (smith, miller) | 2 happens | 0 missing | 810 | 20 | 3.6% | 2.7% | 3.2% |
| Become an apprentice | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Hire yourself out, work for others | 4 propagates | 4 propagates | 4318 | 973 | 45.2% | 40.1% | 31.7% |
| Make and sell goods | 4 propagates | 4 propagates | 2276 | 699 | 66.9% | 61.6% | 47.6% |
| Change occupation | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Fail, lose work or fall into debt | 4 propagates | 4 propagates | 11290 | 1091 | 30.3% | 22.4% | 17.3% |

### Crime

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Steal food, livestock or money | 4 propagates | 4 propagates | 1555 | 375 | 33.6% | 23.2% | 17.9% |
| Rob travellers | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Trespass or poach | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Cheat someone (dodge a debt, withhold dues) | 2 happens | 4 propagates | 2120 | 574 | 4.0% | 2.0% | 2.0% |
| Damage property | 4 propagates | 4 propagates | 653 | 363 | 52.7% | 11.3% | 41.5% |
| Assault or murder | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Conceal evidence or a crime | 4 propagates | 4 propagates | 52 | 51 | 48.1% | 44.2% | 25.0% |
| Be suspected, accused and punished | 4 propagates | 4 propagates | 1428 | 650 | 72.1% | 49.8% | 50.4% |
| Help someone escape justice | 4 propagates | 2 happens | 37 | 24 | 21.6% | 8.1% | 10.8% |

### Fight and defend yourself

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Threaten or intimidate | 4 propagates | 4 propagates | 2712 | 693 | 51.5% | 19.0% | 32.4% |
| Fight over an insult | 4 propagates | 4 propagates | 3663 | 939 | 40.6% | 7.9% | 28.2% |
| Defend family or property | 4 propagates | 4 propagates | 242 | 178 | 33.5% | 31.8% | 24.0% |
| Feud and take revenge | 4 propagates | 4 propagates | 2028 | 537 | 62.6% | 22.9% | 42.5% |
| Form a gang or band | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Join a military force, fight in battle | 4 propagates | 4 propagates | 169 | 98 | 52.1% | 42.0% | 39.6% |
| Desert, dodge service or surrender | 4 propagates | 4 propagates | 16 | 15 | 18.8% | 6.2% | 18.8% |

### Build or destroy relationships

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Make friends and enemies | 2 happens | 3 has consequences | 20118 | 1850 | 3.7% | 0.4% | 2.7% |
| Court someone | 4 propagates | 2 happens | 234 | 190 | 59.0% | 49.6% | 20.1% |
| Marry or refuse marriage | 2 happens | 2 happens | 842 | 527 | 0.0% | 0.0% | 0.0% |
| Have children (world process) | 2 happens | 2 happens | 1599 | 572 | 0.9% | 0.6% | 0.5% |
| Abandon a spouse | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Adopt or foster children | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Reconcile | 3 has consequences | 3 has consequences | 1325 | 633 | 13.5% | 0.5% | 9.4% |
| Betray someone | 4 propagates | 4 propagates | 206 | 133 | 43.7% | 10.7% | 34.5% |
| Care for a sick child or an old relative | 4 propagates | 4 propagates | 964 | 351 | 9.5% | 8.5% | 6.6% |

### Community life

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Visit markets and fairs | 2 happens | 2 happens | 262 | 262 | 0.0% | 0.0% | 0.0% |
| Attend church and festivals | 2 happens | 2 happens | 31412 | 1991 | 0.3% | 0.0% | 0.2% |
| Gossip and spread rumours | 3 has consequences | 3 has consequences | 248 | 174 | 12.9% | 1.2% | 8.9% |
| Witness disputes and events | 3 has consequences | 3 has consequences | 90 | 80 | 12.2% | 0.0% | 10.0% |
| Ask for help, offer hospitality | 4 propagates | 4 propagates | 5369 | 1400 | 40.4% | 29.8% | 31.4% |
| Join a guild or association | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Become respected or disliked | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |

### Travel and migrate

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Visit another settlement | 4 propagates | 4 propagates | 4610 | 916 | 63.3% | 44.3% | 45.3% |
| Run away from home or a master | 4 propagates | 4 propagates | 179 | 118 | 89.4% | 38.0% | 77.1% |
| Seek work elsewhere | 4 propagates | 4 propagates | 1591 | 698 | 90.3% | 62.0% | 82.1% |
| Become a travelling merchant or carter | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Flee a feud, an accusation or an army | 4 propagates | 4 propagates | 125 | 93 | 83.2% | 39.2% | 73.6% |
| Come home again | 4 propagates | 4 propagates | 1540 | 647 | 59.3% | 59.3% | 43.6% |

### Pursue status and power

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Seek a patron, enter a lord's service | 4 propagates | 2 happens | 93 | 61 | 29.0% | 24.7% | 23.7% |
| Petition a lord | 4 propagates | 4 propagates | 356 | 255 | 29.2% | 14.3% | 23.3% |
| Acquire land or property | 4 propagates | 4 propagates | 1011 | 562 | 68.3% | 49.6% | 52.4% |
| Challenge an inheritance | 4 propagates | 1 offered, never happens | 32 | 32 | 71.9% | 65.6% | 43.8% |
| Become a local official (reeve, juror) | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Resist or rebel against a lord | 4 propagates | 4 propagates | 185 | 129 | 88.1% | 49.2% | 69.2% |
| Change allegiance | 4 propagates | 4 propagates | 148 | 94 | 54.1% | 12.8% | 43.2% |

### Learn and change

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Learn a trade | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Develop a skill through practice | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Teach someone | 0 missing | 0 missing | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Turn to or away from religion | 2 happens | 2 happens | 1590 | 922 | 0.0% | 0.0% | 0.0% |
| Become bitter, bold, forgiving (personality change) (world process) | measured elsewhere | measured elsewhere |  |  |  |  |  |
| Change habits after a loss or trauma | 2 happens | 2 happens | 3271 | 1437 | 1.0% | 1.0% | 0.7% |

### Experience the unexpected

| Capability | Village now | Baseline 0e46e20 | Records | People | Caused | Reach others | Lasts 1y+ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Survive a famine or epidemic (world process) | 4 propagates | 4 propagates | 248 | 0 | 91.9% | 88.7% | 68.5% |
| Lose a parent, spouse or child | 2 happens | 2 happens | 3726 | 1464 | 0.9% | 0.9% | 0.6% |
| Be falsely accused | 1 offered, never happens | 1 offered, never happens | 0 | 0 | 0.0% | 0.0% | 0.0% |
| Discover a secret | 4 propagates | 4 propagates | 267 | 148 | 36.3% | 8.2% | 28.1% |
| Be caught in a war | 2 happens | 2 happens | 1577 | 780 | 4.4% | 3.4% | 2.7% |
| Witness a major historical event | 4 propagates | 4 propagates | 598 | 20 | 52.2% | 52.2% | 13.4% |
| Have a chance change your life | 4 propagates | 4 propagates | 1046 | 553 | 63.6% | 62.0% | 51.4% |

## Acceptance scenarios

Could an NPC, with no player, live each of these? A scenario is possible only when every capability it needs at least has consequences. None is scripted.

| Scenario | Village now | Baseline 0e46e20 |
| --- | --- | --- |
| The second son who kills his brother over the inheritance, flees to the forest and robs to eat | 5 of 10 capabilities it needs have consequences: missing assault_murder (missing), forage (missing), rob_travellers (missing), bereavement (happens), reputation (missing) | 4 of 10 capabilities it needs have consequences: missing inheritance_dispute (offered, never happens), assault_murder (missing), forage (missing), rob_travellers (missing), bereavement (happens), reputation (missing) |
| A young woman who refuses a match and makes her own living | 5 of 7 capabilities it needs have consequences: missing marry (happens), reputation (missing) | 5 of 7 capabilities it needs have consequences: missing marry (happens), reputation (missing) |
| A merchant ruined by theft | 5 of 7 capabilities it needs have consequences: missing merchant (missing), market (happens) | 5 of 7 capabilities it needs have consequences: missing merchant (missing), market (happens) |
| An injured farmer keeping his household alive | 7 of 7 capabilities it needs have consequences | 7 of 7 capabilities it needs have consequences |
| An apprentice escaping an abusive master | 4 of 7 capabilities it needs have consequences: missing apprentice (missing), learn_trade (missing), craft (happens) | 4 of 7 capabilities it needs have consequences: missing apprentice (missing), learn_trade (missing), craft (missing) |

## The 100-person, 20-year experiment

Each run follows 100 random residents (fewer when fewer qualify) who are 16+ and live at least 20 years inside the run, and counts what happened to them. 12 runs, so up to 1,200 people.

| Measure | Village now | Baseline 0e46e20 |
| --- | --- | --- |
| left their household or the village | 520 of 1147 (45%) | 381 of 1200 (32%) |
| held two or more occupations | 152 of 1147 (13%) | 244 of 1200 (20%) |
| married or kept a close bond (affection 0.5+) | 879 of 1147 (77%) | 1106 of 1200 (92%) |
| committed a crime (theft, damage, slander, dodging debt or dues, affair, flight) | 633 of 1147 (55%) | 258 of 1200 (22%) |
| were the victim of one | 480 of 1147 (42%) | 232 of 1200 (19%) |
| borrowed or worked off a debt | 659 of 1147 (57%) | 251 of 1200 (21%) |
| rose or fell in standing by 0.15+ | 704 of 1147 (61%) | 257 of 1200 (21%) |
| made an enemy (rivalry 0.4+) | 111 of 1147 (10%) | 55 of 1200 (5%) |
| reconciled with someone | 450 of 1147 (39%) | 342 of 1200 (28%) |
| changed in personality (summed drift 0.3+) | 936 of 1147 (82%) | 6 of 1200 (0%) |
| grew in skill through practice | 0 of 1147 (0%) | 0 of 1200 (0%) |
| hold one causal chain of 3+ years through 3+ kinds of record | 393 of 1147 (34%) | 186 of 1200 (16%) |

How to read the experiment:

- It is the user's proposed 100-person, 20-year test, run inside the feature check on every full run. Each figure
  is a count of people, and every event behind it has a causal record, so any one of them can be traced
  (`village --follow NAME`).
- "Committed a crime" counts theft, damage to property, slander, dodging a creditor, withholding dues, beginning an
  affair and running away. On the village branch 55% did at least one; this is a wide
  definition and all of it is non-violent, because violent crime does not exist yet.
- "Rose or fell in standing" uses a 0.15 change in the standing value; that the village branch has three times the
  baseline's figure partly reflects that standing now moves with work and debt, and the threshold has not been
  checked against what a reader would call mobility.
- "Changed in personality" went from 0% to 82% with the village's life-experience drift. Whether that is too much
  is for the personality rows (coherence, resistance, swings) to judge, not this count.
- "Grew in skill" cannot be measured: there is no skill state that practice raises.

## What the scenarios need

| Scenario | Missing capabilities, in the order the story needs them |
| --- | --- |
| Second son | assault and murder (with a body, a witness or not, a killer who knows); reputation (kin and neighbours who know what he did); bereavement that changes what the family does; foraging in woodland; robbing travellers on the road graph. Inheritance disputes now propagate on the village branch; flight, concealment and the court exist. |
| Young woman seeking independence | marriage that leads anywhere (a refused or chosen match must change later life); reputation. Leaving home, hired work, selling goods and getting land already propagate. |
| Merchant ruined by theft | a travelling merchant or carter occupation; market visits with consequences (prices, sales, losses). Theft, the court and debt already propagate. |
| Injured farmer | possible now. |
| Runaway apprentice | apprenticeship (a master, terms, years); learning a trade; crafts whose work leads somewhere. Running away, flight and seeking work elsewhere already propagate. |

## Proposed order of work (for the village thread)

1. **Give existing records consequences** (cheapest, no new content): marriage, market, bereavement, faith and
   festivals, children, crafts, cheating, friendships. Each needs a later decision or outcome that cites it.
2. **Crime beyond hunger**: assault and murder, theft for gain or revenge, robbery on the road graph, poaching and
   trespass, false accusation actually happening, reputation as a per-person view others act on.
3. **Work and learning**: apprenticeship, learning a trade, skill that practice raises, changing occupation by choice,
   teaching. This also makes "grew in skill" measurable.
4. **Movement and trade**: foraging and woodland survival, travelling merchant or carter on the routes graph,
   gangs and outlaw bands.
5. **Institutions**: reeve, juror, guild; then the takeover interface, which reuses every capability above and adds
   only the player-action test.

## Tests for each capability

| Test | Status |
| --- | --- |
| NPC test (happens with no player) | In the feature check, every full run |
| Consequence-propagation test | In the feature check, every full run (levels 3 and 4) |
| Player-action test | Not built: needs the takeover interface. When it exists, the same capability chosen by a player must resolve through the same situation, action and resolver as an NPC's, and must be scored by the same rows here |
| Acceptance scenarios | In the feature check: possible or not, with the missing capabilities named |
