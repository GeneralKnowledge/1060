# Feature integration

No feature is complete merely because it can be triggered or because it writes
data. It is complete when it changes what someone can know, wants, decides,
does or experiences later.

`python -m history_engine.people.featurecheck` measures that for every feature
of the village. It runs the village in four timelines and three seeds over a
hundred years (about 127,000 person-years, 4 minutes on 4 cores) and judges
four tests per feature, plus how often the feature happens:

| Test | Question | How it is measured |
|---|---|---|
| Trigger | Can the situation actually occur? | Each situation's detected, outranked, busy and resolved counts, per 1,000 person-years. A condition that reads a path the village does not know is reported on its own |
| Decision | Can a person choose differently because of it? | Counterfactuals on every 7th decision: the same person, at the same moment, in the same situation, with one thing changed (a belief removed or flipped, a goal swapped, a kind of memory forgotten, a trait moved by 0.25, the personality they were born with, a flag or secret cleared). Choice noise is fixed by key, so a different choice comes from the change alone |
| Consequence | Does it change the world or another person? | Before and after each resolved action: both people (traits, skills, health, standing, memories, flags, secrets, where they live), their relationship, both households (food, land, animals, goods) and their debts |
| Persistence | Does that change influence later decisions? | Memory kinds written vs read with a value; flags and secrets set vs read true; how far traits move over a life and whether the story can show it |

Wiring probes check the shared layers: whether the harvest depends on who works
the land, whether the simulations use the merged road and river graph, and
whether news reaching the village follows routes.

```bash
python -m history_engine build                                    # once (needs network)
python -m history_engine.people.featurecheck --allow featurecheck_known.txt
python -m history_engine.people.featurecheck --quick              # record, seed 1, to 1080 (~15 s)
python -m history_engine.people.featurecheck --offline --quick    # no build needed (empty world feed)
```

It writes `build/featurecheck/featurecheck.md` (one row per feature and test,
FAIL first) and `featurecheck.json`. Exit status is 1 when a FAIL is not in the
allow list. `featurecheck_known.txt` lists the FAILs at the time the check was
added; remove a line when its feature is fixed (the check names any listed
feature that no longer fails), so the list only shrinks.

Thresholds sit in `featurecheck.T`. A feature that works in a unit test but
resolves less than 0.5 times per 1,000 person-years is a WARN: it is not yet a
working part of anyone's life.

The check only observes: it wraps functions for the length of a run and
restores them, and `tests/test_featurecheck.py` checks the village's records
are identical with and without it.
