# Feature integration

No feature is complete merely because it can be triggered or because it writes
data. It is complete when it changes what someone can know, wants, decides,
does or experiences later.

`python -m history_engine.people.featurecheck` measures that for every feature
of the village. It runs the village in four timelines and three seeds over a
hundred years (about 127,000 person-years and 105,000 decisions, about 8 minutes on
4 cores). It reports five things.

## 1. The integration ladder

Every state feature (memory kinds, flags, secrets, beliefs and claims, goals,
traits, the relationship with the other party, the personality a person was
born with) gets the highest level it reaches:

| Level | Meaning | Evidence |
|---|---|---|
| L0 | never written | nobody carries it in these runs |
| L1 | written, never read | no read anywhere: conditions, decisions, outcome code, the monthly world step |
| L2 | read, changes no decision | read, but no counterfactual changes a decision |
| L3 | starts or stops a situation | removing it makes the situation not arise (or the other person not be found). Remembering something can rightly mean you don't repeat it |
| L4 | changes the choice | removing or moving it changes the action chosen |
| L5 | changes an outcome | the other choice has different effects, or outcome code (the resolver applying a choice, battles, mortality, harvest) reads it with a value |
| L6 | lasting consequence | a choice it changes writes state that itself reaches L3 or more |

Reads are counted where they happen: flags and secrets are watched dicts, so
code that reads `p.flags["maimed"]` directly counts (a counter raising itself
does not). Each read is tagged by phase: detect, decide, outcome or world.

Counterfactuals: the same person, at the same moment, in the same situation,
with one thing changed (a belief tag removed or a claim flipped, a goal
swapped, a kind of memory forgotten, a trait moved by 0.25, the born
personality restored, a flag or secret cleared, the relationship with the
other party set to neutral). The check re-tests the situation's conditions,
the pool the other party comes from (comrades, remembered wrongs, secret
partners) and each option's requirements. Choice noise is fixed by key, so a
different choice comes from the change alone. Every decision of a situation is
sampled until it has 200 samples in a run, then every 7th.

## 2. Tiers, not "more is better"

A person shouldn't act differently all the time because of a minor rumour.
Each feature is judged against the band expected for its tier: the share of
the decisions it could touch that it changes.

| Tier | Features | Band |
|---|---|---|
| Core identity | traits, goals, relationships, born personality | 2 to 40% |
| Strong experience | grief, grievance, betrayal, love, fear, shame, pride, comradeship, gratitude, maimed, veteran, dispossessed, revenge, secrets | 1 to 40% |
| Situational information | news tags, claims, told, witnessed, suspicions, summonses, hidden grain | 0.2 to 20% |
| Historical detail | anything else (where a man fought, old honours) | 0 to 10% |

Below the band is a WARN (weaker than its tier) unless outcome code reads it.
Above the band is a WARN (more influential than its tier should be). The
upper bound counts changed choices only: a situation that exists because of
the feature is not over-influence. Bands are in `featurecheck.T["tiers"]`.

## 3. Cross-system chains

`history_engine/people/data/checks/chains.toml` lists multi-stage chains
(injury, reduced labour, debt, migration; news, belief, decision, political
consequence; and others). A chain completes only when each step's record is
caused by the previous step's record through recorded `cause` links, in at
most 4 links. Records that merely follow in time do not count. The report
says how far each chain gets and why it stops:

- **MISSING mechanism**: the step is never recorded at all.
- **NO LINK**: the step happens, but never because of the step before.

## 4. Whole lives and families

Features can each pass while lives stay a list of unrelated events. So the
check also follows 20 random residents per run (people who live 30+ years
inside it) and every family with three generations, and scores causal
continuity, not any scripted sequence:

- **continuity**: the share of the records in a life that are caused, within
  6 links, by an earlier record of the person's own or close kin's.
- **cross-system**: the share of lives holding one causal chain over 10+
  years through 3+ kinds of record (economy, family, conflict, military...).
- **repetition**: lives whose longest chain is mostly the same situation
  again (a feud that loops with nothing new happening).
- **generations**: families in which one causal chain runs from the
  grandparents' generation to the grandchildren's (by who acts or is acted on).

The report ends with the longest chains through a few lives and families, to read.

## 5. Causal quality

The ladder says whether a feature matters. `data/checks/expectations.toml`
says where and how it should matter, written from what the feature means, not
copied from the pack's weights:

| Test | Question | Measure |
|---|---|---|
| Direction | Does more of it push choices the expected way? | Of counterfactual changes between a `toward` and an `away` action, the share that go the right way |
| Context | Does it matter where it should? | Share of its decision changes inside its context situations |
| Specificity | Does it stay out of unrelated decisions? | Change rate outside its context against inside |
| Persistence | Does a memory still matter years later? | Change rate under 1 year, 1-5 years and 5+ years after the memory formed |
| Interaction | Does it combine with other features? | For listed pairs (grievance and vengeance, fear and courage...), how often A's effect depends on B |

Also checked:
- **Personality change**:
  - explained by recorded experiences;
  - coherent: a clear lifetime change goes the way of the person's largest kind of experience;
  - resistant: no single incident moves a trait more than 0.2 or decides most of its change;
  - stable: few trajectories swing back and forth;
  - varied: two people with the same experience do not change by exactly the same amount.
- **Debt causes**: the share of borrowing decisions that trace back to something other than chance (a harvest, a shortage of hands, a death).

## 6. Triggers, consequences and wiring

- Each situation: detected, outranked, busy and resolved counts per 1,000 person-years.
- Each action: what it changes (both people, their relationship, both households, their debts).
- Wiring probes for the shared layers:
  - labour: does a household with a person fewer sow less?
  - crew: does the village tell the economy who works?
  - graph: do the simulations use the merged road and river graph?
  - news: do news delays follow routes?

## 7. A frozen, versioned baseline

```bash
python -m history_engine build                                    # once (needs network)
python -m history_engine.people.featurecheck --allow featurecheck_known.txt --compare baseline/featurecheck-0e46e20.json
python -m history_engine.people.featurecheck --freeze baseline/featurecheck-<commit>.json   # after a major change
python -m history_engine.people.featurecheck --quick              # record, seed 1, to 1080
python -m history_engine.people.featurecheck --offline --quick    # no build needed (empty world feed)
```

`baseline/featurecheck-0e46e20.json` holds the 12 configurations on PR 67 at
0e46e20: each feature's status, level, rate and frequency, and the versions it
was measured on: commit, uncommitted changes, a hash of the simulation code
(everything in history_engine except the check), the pack, and the check
itself (featurecheck.py, chains and expectations). Every comparison prints
both sets of versions and says which changed. When only the simulation code or
pack changed, differences come from that change. When the check changed, it
says the measurement may explain them. `--compare` lists what got better, what got worse (level
down, status down) and what moved by more than a quarter, so a fix to one
feature that breaks another shows up. `--fail-on-regression` makes anything
worse exit 1. The same seeds give the same runs, so a difference comes from a
code or pack change.

The check writes `build/featurecheck/featurecheck.md` (FAIL first in each
section) and `featurecheck.json`. Exit status is 1 when a FAIL is not in the
allow list. `featurecheck_known.txt` lists the FAILs on the baseline; remove a
line when its feature is fixed (the check names any listed feature that no
longer fails), so the list only shrinks.

The check only observes. It wraps functions for the length of a run and
restores them. `tests/test_featurecheck.py` checks that the village's records
are identical with and without it.

## 8. Capability catalogue

What a person can attempt (92 capabilities in eleven areas), six acceptance scenarios, interactions, belief checks and the 100-person
cohort are part of the same check (targeted tests: `capcheck`). See [people_capabilities.md](people_capabilities.md); the data is
`data/checks/capabilities.toml`.

## 9. Rank, opportunity and hard gates (2026-12-20)

- `society:decision_space` gives, for each rank (the manor's lord, else occupation), the kinds of situation and
  action ever offered and how many decisions actually came per adult person-year. `society:power_widens_choice`
  warns when the lord is offered fewer kinds of situation than the median commoner rank, and
  `society:power_brings_decisions` when he faces fewer decisions a year. Holdings and office should add
  decisions; adding situations only to move these numbers is not the fix (docs/people_capabilities.md and the
  World Completeness Framework).
- Scenario rows count, separately and never as one score, how many needed capabilities are available, runnable
  (happen in the runs), causal, emergent and counterfactually verified.
- Memory reads through `mind.reputation` (which walks a person's memories itself) are counted.
- `belief:truth_blind` and `wiring:truth_blind` can never be allow-listed: they FAIL the exit status on any
  branch that reads hidden truth in a decision, the frozen baseline included.

## 10. Realm prototype acceptance (realmcheck, 2026-12-20)

`python -m history_engine.people.realmcheck [--quick] [--results build/realm/results.json] --out build/realmcheck`
judges the realm prototype (PR 72, `history_engine/realm/`) against the World Completeness Framework's
milestone 2-3 tests: paired same-person runs A-F (holding adds relevant options, judged per seed; holding
changes the life; losing it brings vulnerability; office sustains its holder), the evidence chain
holding -> requires -> decision -> world change -> later consequence, competing rights, identical holdings
with different beliefs, forced removal naming the missing requirement, institutions removed one at a time,
delegation, every rank deciding, and two probe rows that can never be allowed: `realm:decision_process`
(every recorded decision goes through `mind.decide`) and `realm:truth_blind` (no hidden truth read while
deciding; another household's private stores warn). With `--results` the probe rows are skipped.
It runs on a branch that has `history_engine/realm/`; the tests here need only the judge.
