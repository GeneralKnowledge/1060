# Entity: Self Model (identity and personality) and the Evolution Lab

Design only so far. Nothing here changes an engine, a default, the resident simulation or a running application.

| File | What |
|---|---|
| [IDENTITY_SPEC.md](IDENTITY_SPEC.md) | Entity Identity and Personality Specification: the Self Model (layers, nine dimensions), autobiographical memory, Commonplace as the window on the world (claims vs beliefs), reflection, evolution rules, behavioural expression, build order, open choices |
| [EVOLUTION_LAB.md](EVOLUTION_LAB.md) | Entity Evolution Lab: a population of personality configurations in one simulated world, experiments A–F, measurements, staging and costs |
| `schemas/identity.schema.json` | draft contract `identity/0.1` (items, changes, snapshots), same JSON Schema subset and provenance shape as `experiments/contracts` |
| `make_fixtures.py`, `fixtures/` | 19 labelled fixtures |
| `check_fixtures.py` | checks the fixtures with `experiments/contracts/validator.py` |

```bash
python3 experiments/entity/make_fixtures.py
python3 experiments/entity/check_fixtures.py   # 19/19 fixtures as labelled
```
