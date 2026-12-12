# Evolution Lab L1: results (cloud only, 2026-12-12)

L1 = the Self Model v1 runtime (Python reference), the Lab harness, a control adapter and a Self Model entity, all on
the **fake speaker** (time model, canned text), scripted humans and a fake Discord. No model, no network, no laptop.
Stopped here for review as asked; L2 (30-day world, news) and any laptop work are not started.

```bash
python3 -m unittest discover -s experiments/entity/tests -v            # 23 Self Model tests (+7 Lab tests skipped)
LAB_SHAREDCHAT=<worktree of claude/project-thread-7gt8wp>/experiments/sharedchat \
  python3 -m unittest discover -s experiments/entity/tests -v          # all 30
python3 experiments/entity/check_fixtures.py                           # 19/19 schema fixtures
LAB_SHAREDCHAT=... python3 experiments/entity/run_lab.py --days 28 --seeds 0,1 --out /tmp/l1runs   # ~55 s
```

## Acceptance criteria (user, 23:03Z) and the tests that cover them

All 30 pass (`Ran 30 tests in ~5 s, OK`).

| Criterion | Test(s) | What is checked |
|---|---|---|
| Persistence | `Persistence.test_restart_reproduces_snapshot_and_card`, `Lab.test_outputs_valid_and_selfmodel_survives_the_run` | close the database, drop the object, `load()`: identical snapshot, identical compiled card, same audit head; after a 8-day Lab run the reloaded store equals the live one |
| Evidence enforcement | `Evidence.*` | nonexistent id, retracted (inactive) episode, private-scope evidence behind a public item, global layer in a private scope, missing evidence / confidence / extractor, stop-word and not-in-evidence subjects: each rejected with its reason |
| Change enforcement | `Changes.*` | bounds (owner can't push past `hi`), weekly rate limit (asked +0.08, clipped to +0.03, then held), thresholds, single-source cap, owner lock (model rejected; model can't unlock), prohibited layers (core/value rejected for a model, owner rename applied), reversal (new version restores the old value; v1→v2→v3 all kept) |
| Audit integrity | `Audit.*` | every proposal has one change record and one audit record with an outcome; editing a stored change row, or deleting an audit row, makes `verify_audit()` fail (also after reload) |
| Control isolation | `Lab.test_control_isolation` | the control is PR 37's own `Resident` + `Identity` classes; no Self Model; no card text ever reaches its speaker; separate speaker instances; its run is bit-identical whether or not a Self Model entity ran first in the same process |
| Deterministic replay | `Determinism.*`, `Lab.test_deterministic_replay` | same initial state + proposals + events → identical change log, audit hash and snapshot; same seed → identical Lab fingerprint; a different seed differs |
| No accidental autonomy | `Lab.test_no_accidental_autonomy` | socket connect, `create_connection`, `urlopen` and `subprocess.Popen` patched to fail during a run: nothing called them; `lab/`, `selfmodel/` and `run_lab.py` contain no network/process code; adapter is `FakeDiscord`, speaker is `FakeSpeaker`; `run_lab.py` has no real-model option |
| Atomic updates | `Atomic.test_crash_leaves_no_partial_change` | a simulated crash after the item write but before the audit, and just before commit: memory and disk both show no trace of the change; the retry then applies normally |
| Idempotency | `Idempotency.*` | retrying a `change_id` returns the first record and changes nothing; the same id with a different body raises; a reflection that crashed mid-plan is re-run from its stored plan, and a third run adds nothing |
| Schema evolution | `Persistence.test_unknown_schema_refused_and_migration_explicit`, `test_legacy_resident_import` | snapshots and records carry `identity/0.1`; an unknown stored version is refused; a registered migration is applied explicitly; the old resident JSON comes in only through `import_resident()` (method `imported`; "let", "don", "help" dropped) |
| History survives (your question) | `Evolution.test_long_history_survives_reflections_corrections_restarts_reversals` | 12 simulated weeks of daily and weekly reflections with a restart **every week**, then an owner revert, an owner lock and a forget request (all of one person's episodes): after a final restart every version is schema-valid, names the change that made it, links to the version it superseded, and every current item walks back to its v1; the audit chain verifies |

Also: `test_no_drift_from_noise` (26 weeks of sign-symmetric random feedback, 5 seeds: no set point moves),
`test_directed_change...` (4 people laughing every other day for 10 weeks: playfulness set point +0.05 exactly once),
`test_single_critic...` (one person telling it off for a month: a relationship note about them; no global change).

## Changes made to the design while building (now in the spec)

- **Reflection records.** A reflection stores its plan of proposals before applying any; a retry re-applies the stored
  plan. Without this, a retried day re-planned from a state the first attempt had already changed and produced a
  different proposal under the same id (the test caught it).
- **Snapshots are copies.** The first version returned live objects, so a later change altered a snapshot already
  taken (the crash test caught it).
- **`decay`** is a runtime-only op (interest half-life), added to the schema.
- **Sign-symmetric signals.** The first noise test moved empathy's set point by 0.10 in 26 weeks, because "thanks" had
  no negative counterpart: random feedback was one-sided. Each dimension now has a positive and a negative signal.

## What the 28-day runs show (fake speaker, 2 seeds; plumbing evidence, not experiment results)

| config | seed 0 posts | seed 1 posts | missed direct (s0, s1) | sociability set point after (s0) | playfulness set point after (s0) | active interests (s0) |
|---|---|---|---|---|---|---|
| control | 179 | 208 | 24/110, 14/123 | n/a | n/a | n/a |
| thoughtful_human (0.50 / 0.50) | 146 | 159 | 34/110, 46/123 | 0.55 | 0.55 | discord, pineapple, sourdough, vram |
| inventor (0.60 / 0.75) | 156 | 185 | 30/110, 36/123 | 0.65 | 0.8 | discord, pineapple, snacks, sourdough |
| philosopher (0.35 / 0.40) | 107 | 131 | 63/110, 70/123 | 0.4 | 0.4 | changes, pineapple, sourdough |
| journalist (0.65 / 0.40) | 176 | 187 | 22/110, 29/123 | 0.7 | 0.45 | corners, galaxy, pineapple, vram |
| machine (0.30 / 0.20) | 96 | 104 | 70/110, 75/123 | 0.35 | 0.25 | pineapple, sourdough |
| emergent (0.50 / 0.50) | 146 | 159 | 34/110, 46/123 | 0.55 | 0.55 | discord, pineapple, sourdough, vram |
| x_withdrawn (0.05 / 0.30) | 56 | 68 | 94/110, 100/123 | 0.1 | 0.3 | none |

Full rows: `results/l1-28day-summary.json`.

**Findings, stated plainly:**
1. **Personality reaches behaviour through sociability only, so far.** Emergent and thoughtful human have the same
   sociability and playfulness, and they made *identical* decisions. `test_gap_most_dimensions_do_not_reach_behaviour_yet`
   pins this: scepticism, assertiveness, drive, caution and independence change the prompt only. That is your
   distinction exactly: L1 shows parameters change the prompt and the speaking rate; it does not show personality
   changes behaviour. That needs the P4 bindings (decision engine, agenda, reflection) as its own milestone.
2. **Sociability gates direct questions too.** Low-sociability configurations miss most direct questions (machine
   70/110, withdrawn 94/110), because the resident's talkativeness scales every speaking chance. The EAS design
   answers direct questions with probability 0.95 whatever the mood. The binding should exempt them (P4).
3. **The scripted world is positively skewed, so set points rise.** In the default stream, people laugh and engage
   far more than they groan or tell it off, and nothing in it produces the negative signals. Every configuration's
   sociability set point rose by 0.05 in the first month (the maximum per 90 days), and most playfulness set points
   did too. The rules worked as written. Whether a steady one-sided signal *should* count as character-forming
   experience is a design question (new Q2b below).
4. **Interests are still keyword-based.** Active interests are mostly real subjects (pineapple, sourdough, vram,
   galaxy), but filler gets through ("changes", "corners"), and budding lists are noisy. The stop-word and
   recurrence rules are a stand-in; a model topic extractor is P2/P4 work.
5. **Initiatives don't vary by personality** (13 and 11 for every entity on seeds 0 and 1). They come from the
   resident's opinion loop, which isn't bound to the Self Model yet.

## Not done in L1 (by design)

No real model, no L2 world or news stream, no laptop run, no Memory Steward wiring (episodes are an in-memory
stand-in), no model reflection (`reflect.py` is a rule stand-in), no Rust port. Swift/Rust untouched.

## New open question

**Q2b.** Should a dimension respond to a steady one-sided signal (people often laugh at it, so it grows more playful),
or only to change relative to its usual experience? The first is closer to how people are shaped by their
surroundings; the second resists a skewed environment. Recommendation: baseline-relative for set points (they should
reflect a change in experience) and absolute for the current value (mood follows what's happening now).
