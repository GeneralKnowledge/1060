# Entity: Self Model (identity and personality) and the Evolution Lab

Design plus the L1 and L1.5 builds: the Self Model runtime (Python reference) and the Lab harness, cloud only, fake speaker.
Nothing here changes an engine, a default, the resident simulation or a running application. Results:
[L1_RESULTS.md](L1_RESULTS.md), [L1_5_RESULTS.md](L1_5_RESULTS.md) (personality behaviour discrimination).

| File | What |
|---|---|
| [IDENTITY_SPEC.md](IDENTITY_SPEC.md) | Entity Identity and Personality Specification: the Self Model (layers, nine dimensions), autobiographical memory, Commonplace as the window on the world (claims vs beliefs), reflection, evolution rules, behavioural expression, build order, open choices |
| [EVOLUTION_LAB.md](EVOLUTION_LAB.md) | Entity Evolution Lab: a population of personality configurations in one simulated world, experiments A–F, measurements, staging and costs |
| `schemas/identity.schema.json` | draft contract `identity/0.1` (items, changes, snapshots), same JSON Schema subset and provenance shape as `experiments/contracts` |
| `make_fixtures.py`, `fixtures/` | 19 labelled fixtures |
| `check_fixtures.py` | checks the fixtures with `experiments/contracts/validator.py` |
| `selfmodel/policy.py` | L1.5 binding matrix (every dimension -> behavioural pathway, test, constraint) and the pure policy functions |
| `selfmodel/` | Self Model v1: `runtime.py` (rules, transactions, idempotency, audit chain, SQLite, schema check, reflection records), `dims.py` (9 dimensions, 14 configurations), `compiler.py` (character card), `reflect.py` (rule stand-in for model reflection), `episodes.py` (stand-in for Memory Steward episodes), `legacy.py` (explicit import of the old resident identity) |
| `lab/` | L1 harness: `world.py` (resident trace + scripted reaction streams), `entities.py` (control = PR 37 resident unchanged; Self Model entity), `harness.py` (run + record + fingerprint), `measure.py` (incl. sociability channels), `probes.py` (L1.5 per-dimension probes); worlds include six environments |
| `run_lab.py` | L1 runner (fake speaker only) |
| [PATHWAYS.md](PATHWAYS.md), `selfmodel/pathways.py`, `schemas/pathway.schema.json` | resident integration contract (pathway/0.1, frozen 2026-12-13): six decision interfaces (belief, challenge, agenda, revision, reading, verification), decision records, replay conformance + coverage (missing invocations) |
| `lab/pathway_world.py`, `make_pathway_golden.py`, `fixtures/pathways/golden.json` | scripted situations + reference agent; golden decisions any implementation must reproduce |
| [L2_D1.md](L2_D1.md), `tests/test_d1.py`, `run_d1.py` | L2 step D1: the Self Model entity on the resident's day baseline (presence, activity curve, active/resting/sleeping, room mood) |
| `run_envs.py` | L1.5 environment matrix + probe table -> `results/l1_5-*.json` |
| `tests/` | 25 Self Model tests, 7 Lab tests, 17 behaviour tests, 28 pathway tests (Lab ones need `LAB_SHAREDCHAT`, the resident package from PR 37) |
| `results/l1-28day-summary.json` | 8 entities x 28 days x 2 seeds, fake speaker (L1, frozen) |
| `results/l1_5-env-matrix.json`, `l1_5-probes.json`, `l1_5-long84.json` | L1.5 environments (6 x 4 configs x 2 seeds x 42 days), probes, 84-day runs |

```bash
python3 experiments/entity/make_fixtures.py
python3 experiments/entity/check_fixtures.py   # 19/19 fixtures as labelled
LAB_SHAREDCHAT=<checkout of claude/project-thread-7gt8wp>/experiments/sharedchat \
  python3 -m unittest discover -s experiments/entity/tests -v      # 85 tests, ~2.5 min (D1 tests need 7gt8wp at c19ce09+)
```
