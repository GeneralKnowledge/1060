# Feature integration

No feature is complete merely because it can be triggered or because it writes
data. It is complete when it changes what someone can know, wants, decides,
does or experiences later.

`python -m history_engine.people.featurecheck` measures that for every feature
of the village. It runs the village in four timelines and three seeds over a
hundred years (about 127,000 person-years and 105,000 decisions, 5 minutes on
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

## 4. Triggers, consequences and wiring

- Each situation: detected, outranked, busy and resolved counts per 1,000 person-years.
- Each action: what it changes (both people, their relationship, both households, their debts).
- Wiring probes for the shared layers:
  - labour: does a household with a person fewer sow less?
  - crew: does the village tell the economy who works?
  - graph: do the simulations use the merged road and river graph?
  - news: do news delays follow routes?

## 5. A frozen baseline

```bash
python -m history_engine build                                    # once (needs network)
python -m history_engine.people.featurecheck --allow featurecheck_known.txt --compare baseline/featurecheck-0e46e20.json
python -m history_engine.people.featurecheck --freeze baseline/featurecheck-<commit>.json   # after a major change
python -m history_engine.people.featurecheck --quick              # record, seed 1, to 1080
python -m history_engine.people.featurecheck --offline --quick    # no build needed (empty world feed)
```

`baseline/featurecheck-0e46e20.json` holds the 12 configurations on PR 67 at
0e46e20: each feature's status, level, rate and frequency, plus the pack and
chain-file hashes. `--compare` lists what got better, what got worse (level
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
