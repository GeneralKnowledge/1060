# Living Atlas architecture

Living Atlas is a simulation-first game (decided 2026-12-22): the people, households and world exist and change
whether or not anyone is watching, and everything the player sees is a way of experiencing that simulation.
Design doc with the reasoning and later phases: https://claude.ai/artifact/7D2BzaS1X3HsTmDu1Bk9WU

North star: **a world of lives, not a collection of locations.**

## The rule that makes it simulation-first

**Observation never changes outcomes.** Where the camera points, who is followed, which representation draws a
person and how fast time runs must not change a single event in the world.

- Presentation detail may follow the camera (finer animation, interpolation, richer cards).
- Simulation detail may differ between people, but only by world state (household, office, situation, a crisis
  in progress), never by the camera or the player's attention.
- Test: `tests/test_atlas_independence.py`. Today it proves the exporter's hooks and the layout seed leave the
  records and consequence ledger unchanged. In live mode the same digest is compared across camera paths and
  follow targets.

## Five systems

| System | Owns | Code today |
|---|---|---|
| A. World | Places, buildings, parcels, roads, water, resources; their ids and physical state | `atlas/layout.py`, `atlas/village.py` (exporter side: must move into the simulation, Phase 1 step 2) |
| B. People | Persons and households: identity, relationships, holdings, skills, needs, personality, memories, beliefs, history | `people/village.py` (Person), `people/mind.py`, `realm/` holdings |
| C. Simulation | Clock, work, food, production, trade, births, deaths, inheritance, decisions, consequences | `people/work.py`, `people/activity.py` (consequence ledger), `realm/`, `region/` |
| D. Experience | Rendering, animation, sound, camera, interaction, cards, chronicle, following | `atlas/export.py`, `atlas/village.py` (feed writers), `atlas_client/` (Godot) |
| E. Historical record | Provenance, confidence, gaps; documented vs inferred vs simulated | Provenance and coverage labels on every exported object; evidence adapter |

A, B and C together are the simulation. D reads only the world feed. E labels everything that crosses.

## Interfaces

| Boundary | What crosses | What never crosses |
|---|---|---|
| World to simulation | Places, buildings, parcels, roads with ids and state; who holds or uses each | How a place is drawn |
| People to simulation | Person and household state; decisions through one choice point (`mind.decide`) | Truth a person cannot know |
| Simulation to experience (the feed) | Ids, place-level positions, activity states, day plans, events with cause links, appearance inputs | Rendering choices; the client imports no simulation code |
| Experience to simulation | Commands from the player's own person (actor, intent, target, means), resolved by the simulation | Direct edits to world state |
| Historical record to everything | Provenance and coverage per object and event | Overrides of the simulation's established reality |

Checked by `python -m history_engine.atlas.boundaries` (also run in the test above):

1. no simulation module imports `history_engine.atlas`;
2. the atlas reads the simulation only through the listed entry points (`EXPORTER_READS`);
3. the Godot client loads only the feed, its kit, shaders, fonts and scripts; starts no processes, opens no
   network connections, and writes no file but the audit report.

## The world feed

Current format: `atlas-village/1` (village slice) and the realm region export, written as `world.json`,
`months.json`, `weeks.json`. Target: `atlas-feed/2`, the same files plus the fields below. Replay and a later
live mode produce the same feed, so the client never needs to know which it is watching.

| Part | In `atlas-village/1` | Added in `atlas-feed/2` | Produced by |
|---|---|---|---|
| World objects | Ids, kind, polygon, provenance, coverage (layout made at export) | Objects created by the simulation at world creation; physical state (condition, stores, crop) changed only by records | Simulation (Phase 1 step 2, village thread) |
| People | Id, name, sex, birth, household, occupation | `appearance`: the recipe inputs (age band, sex, wealth band, occupation, household palette seed), computed once | Feed writer, from simulated facts |
| Households | Id, class, building | Holdings by world object id (toft, strips, animals) | Simulation |
| Events | Month records with causes, actor, target | Unchanged; cause links stay the chronicle's source | Simulation |
| Weekly activity | Person, activity, place object | Place object named by the simulation, not picked by the exporter | Simulation |
| Day plans | None | Per person per day: slots dawn, morning, midday, afternoon, evening, night, each an activity state (verb, place id, optional target); events override | Simulation (Phase 1 step 4, village thread) |
| Commands | None | Player commands and their resolution records | Simulation (later) |

**Activity state** = verb (working, visiting, travelling, resting, attending, sleeping, away), place id, optional
target id. The simulation says what a person is doing; the renderer decides how to show it.

**Coherence invariant** (Phase 1 step 4): a person has exactly one activity state per day slot, and every change of
place either has a route on the road graph or is a recorded absence (travel, service, work away).

## Representation tiers

Every tier reads the same appearance recipe, keyed by person id, so a person keeps colouring, clothing palette and
build across tiers; only fields the simulation changed (age, wealth, occupation) change the recipe.

| Tier | Code | Chosen when |
|---|---|---|
| Detailed figure | `figures.gd` | Followed or selected, in the open story, or large on screen |
| Shared-body sprite | `sprite_people.gd` (Emberglass-derived bodies, private use, see `atlas_client/ASSET_PROVENANCE.md`) | Everyday population at settlement zoom |
| Distant figure | to build | Small on screen |
| Activity marker | to build | Region zoom, or crowds past a budget |

Visual importance (followed, selected, in the open story, in a current event, followed household) is a
presentation score and never feeds back into the simulation.

## Phase 1: a coherent living village (Ashford slice)

| Step | Owner | Test |
|---|---|---|
| 1. Freeze boundaries: this doc, feed spec, boundary check, independence test | this branch | `tests/test_atlas_independence.py` |
| 2. World into the simulation (tofts, strips, mill, church, lanes as simulation objects) | village thread (PR 67) | Every adult's weekly place resolves to a world object id; layouts repeat from the seed |
| 3. One identity everywhere (ids, appearance recipe in the feed) | this branch, after step 2 | Same id, palette, household across 10 years and all tiers |
| 4. Day plans + coherence invariant | village thread | Zero conflicts over 30 years and 3 seeds; independence digest still matches |
| 5. Population rendering tiers, `main.gd` split | this branch | Bench 150 villagers + 5,000 extras; tier changes keep position and palette |
| 6. Recognisable over time: follow anyone, cards into their life, chronicle causes | this branch | Stranger test on a cottar, a villein and the smith |
