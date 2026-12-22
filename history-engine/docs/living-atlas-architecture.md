# Living Atlas architecture

Living Atlas is a simulation-first game (decided 2026-12-22): the people, households and world exist and change
whether or not anyone is watching, and everything the player sees is a way of experiencing that simulation.
Design doc with the reasoning and later phases: https://claude.ai/artifact/7D2BzaS1X3HsTmDu1Bk9WU

North star: **a world of lives, not a collection of locations.**

> A person must have a life whether or not we render them. A house must exist whether or not the camera can see it.
> And the world must continue to make sense whether or not we're watching.

## The rule that makes it simulation-first

**Observation never changes outcomes.** Where the camera points, who is followed, which representation draws a
person and how fast time runs must not change a single event in the world.

- Presentation detail may follow the camera (finer animation, interpolation, richer cards).
- Simulation detail may differ between people, but only by world state (household, office, situation, a crisis
  in progress), never by the camera or the player's attention.
- Test: `tests/test_atlas_independence.py`.
  - The village run under the exporter's read-only hooks and a plain run give the same digest of every record,
    every consequence-ledger entry in full (nested effects included; a value that isn't plain data fails the test
    rather than being skipped) and every person's end state.
  - Two layout seeds must give different geometry (the test checks that they do) and identical simulation facts:
    the whole feed is compared after removing only the fields classed as layout (`GEOMETRY`: position, points,
    polygon, size, angle, seed, width; the terrain grid). Until step 2, the layout also cuts land into strips, so
    parcels are compared as acres per possessor and a week's place as the kind of object and whose it is.
  - In live mode the same digest is compared across camera paths, follow targets and render tiers.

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

Checked by `python -m history_engine.atlas.boundaries` (also run in the test above). It is a **static boundary
check, not a sandbox**:

1. no simulation module imports `history_engine.atlas`. Imports are read with Python's `ast` (absolute,
   relative, inside functions); a literal `__import__`/`import_module` name is checked like any import, and a
   computed one is reported because the check can't see it;
2. the atlas imports simulation code only through the listed entry points (`EXPORTER_READS`);
3. the Godot client, scanned recursively, loads only the feed (`res://data/`, `res://data_<name>/`), `kit/`,
   `shaders/`, `fonts/` and its own files (prefixes end at a folder, so `res://database/` is refused); uses no
   process, network or file-moving API; writes no file but the audit report; and uses the JavaScript bridge only
   to read its URL options and the screen's pixel ratio.

What it can't see: resource paths assembled at run time (the data folder is `"res://" + <arg>`), and APIs not on
its list. Outcomes are proved by the independence test, not by this check.

## The world feed

The feed is the contract between two systems that change independently. Its executable form is
`history_engine/atlas/feed.py` (`python -m history_engine.atlas.feed <folder>`), standard library only; a full
example that passes it is `docs/atlas-feed-example.json`. Both are checked in `tests/test_atlas_independence.py`,
along with the village export itself.

Files: `world.json` (what exists and who), `months.json` (events and the state after each month), `weeks.json`
(weekly activity), and `days.json` (the simulation's day plans for the months it kept them, `--day-months N`,
default 1: about 1.75 MB a month for a 55-household village, so a window rather than the whole year). Every file
carries the same `schema`: `atlas-village/1` today, `atlas-feed/2` once the additions below are written. Replay
and a later live mode produce the same feed.

How the client uses day plans: inside a planned week, play runs a clock by the hour (Monday to Sunday) and each
person stands where their plan puts them at that hour. Sleeping and away are not drawn. A walk is drawn along the
roads in its `route`, between the points where the walker joins and leaves each road; the route and its timing
are simulated, the line along a road is the renderer's. A plan's `target` is a person or object id; activity names
(demesne, fields, housework) go in `activity`, and the exporter moves them there until the simulation does.

| Part | Required | Optional | Added in `atlas-feed/2` | Produced by |
|---|---|---|---|---|
| World objects | `id`, `kind`, `provenance`, `coverage`, `coverage_note`, `placed_by`, plus per kind (house: `household`, `pos`, `size`; parcel: `polygon`, `acres`, `possessor`; ...) | `name`, `field`, `source`, `seed`, `angle` | Created by the simulation at world creation; `state` (condition, crop, working) changed only by records | Simulation (step 2, village thread) |
| Households | `id`, `kind`, `class`, `building` (null once a household has broken up and its house passed on) | `head_at_start`, `settlement` | `holdings`: world object ids | Simulation |
| People | `id`, `name`, `sex`, `born`, `household` | `occupation`, `origin`, `incomer`, `first_household` | `appearance` (below) | Feed writer, from simulated facts |
| Events (`records`) | `id`, `kind`, `category`, `text`, `causes` | `actor`, `target`, `week` | none | Simulation |
| State (`months[].state`) | `people`, `buildings` | `parcels`, `beliefs`, `watches` | `objects`: each changed field of a world object that month as `{from, to, record}` | Simulation |
| Weekly activity | `[person, activity id, activity, place object, note]` | none | Place named by the simulation, not picked by the exporter | Simulation |
| Day plans | none | none | `day_plans["<week>:<day>"][person]` = ordered entries | Simulation (step 4, village thread) |

**Ids and references.** An id is unique within its kind, made of letters, digits and `_ . : -`, and never reused
or renumbered for the life of a world: persons `gen:<village>:<n>`, households `<village>:h<n>`, buildings
`bld:<...>`, parcels `strip:<n>`, records `v:<n>`. Every reference must resolve inside the feed, except a record's
`causes`, which may name a record outside the feed's window or a non-record cause (`fact:`, `start`, `roll:`,
`news:`, `cmd:`); the client shows such a cause as "earlier, not in this feed".

**Time and order.** `unit` = year x 12 + month (0 = January). Weeks are indexed from 0 in time order, four per
month. Within a month, records appear in id order, which is the order they happened. Day-plan times are hours from
midnight (0 to 24), entries ordered and non-overlapping.

**State and events.** Records are events: something happened, with causes. `state` is what is true after a month,
and `weeks` what each person was doing. A state entry never carries event fields and a record never carries state;
the client derives a person's story from records and shows state as the background.

**Missing, unknown and uncertain.** A field the simulation doesn't model is absent, never filled with a guess; the
world's `meta.missing` lists each gap with its owner. Something modelled but unknown to the simulation at that time
is `null`. Historical uncertainty is carried by provenance (`real-world evidence` vs `world-generated` vs
`simulated`) plus `source` and `coverage_note`; a confidence value, when one exists, goes beside the evidence it
describes, never into a simulated fact.

**Activity state.** The simulation says what a person is doing; the renderer decides how to show it. A day-plan
entry is `start`, `end` (hours), `verb` (sleeping, working, eating, travelling, visiting, meeting, attending,
resting, away), `place` (object id), and optional `target` (person or object), `activity`, `from`/`to` for travel,
`record` and `interrupted_by` (the record that ended it early). The six named periods (dawn, morning, midday,
afternoon, evening, night) are the first schedule and a presentation grouping, not the simulation's resolution:
activities start and end at any time, travel takes time, and events interrupt plans.

**Coherence invariant** (step 4): a person's entries never overlap, and every change of place is a `travelling`
entry along a road or path, or a recorded absence (`away` with its record).

**Appearance.** `appearance.identity_seed` is always the person's id, so the colouring and build that make a
person recognisable never change with marriage, a move or an inheritance. `age_band`, `sex`, `wealth_band` and
`occupation` (clothing, wear, posture) are recomputed whenever the simulation changes them, so the feed carries the
current recipe at each point in time. The village exporter writes it on each person in `world.json` and in every
`months[].state.people` entry. Bands: `age_band` child (under 12), youth, adult, older (50+), elder (62+);
`wealth_band` lordly, middling, poor or unfree, from the household's simulated class (a lord's servants are not
lordly). The client takes dyed cloth from the wealth band, not from the household.

## Representation tiers

Every tier reads the same appearance recipe. Its identity seed is the person id, so a person keeps colouring and
build across tiers and through life; clothing and wear follow the recipe fields the simulation changes (age,
wealth, occupation).

| Tier | Code | Chosen when |
|---|---|---|
| Detailed figure | `figures.gd` | Followed or selected, in the open story, or large on screen |
| Shared-body sprite | `sprite_people.gd` (Emberglass-derived bodies, private use, see `atlas_client/ASSET_PROVENANCE.md`) | Everyday population at settlement zoom |
| Distant figure | `tiers.gd` (one MultiMesh of upright shapes in the person's cloth colour, kept about 10 px tall) | Camera wider than 450 m, or anyone important out to 5,200 m |
| Activity marker | `tiers.gd` (one label per field, the village, or a place: how many people and what most are doing, standing at their mean drawn position) | Camera wider than 2,600 m, or past 2,000 distant figures |

Visual importance (followed, selected, in the open story, in a current event, followed household) is a
presentation score and never feeds back into the simulation. Today the client counts the selected person, the
followed life and that person's household as important. The main loop works out each person's position and cloth
once (`drawn`), and every tier draws from it, so a change of tier cannot move or recolour anyone; the audit
(`--audit`) reports each person's tier and cloth so this can be checked between views.

## Phase 1: a coherent living village (Ashford slice)

| Step | Owner | Test |
|---|---|---|
| 1. Freeze boundaries: this doc, feed contract, boundary check, independence test | this branch (PR 75) | `tests/test_atlas_independence.py` |
| 2. World into the simulation: houses and holdings, tofts and strips, church and churchyard, mill and works, roads, paths and water, common, meadow and woodland, each with id, physical properties, ownership or use. Geometry is not a source of arbitrary gameplay effects | village thread (PR 67) | Every adult's weekly place resolves to a world object id; layouts repeat from the seed; feed validates |
| 2b. The atlas draws the simulation's objects: positions, sizes, holders and conditions from `Village.places`, weekly places from `Work.located`, monthly object changes with their cause records in `months[].state.objects`; the atlas only adds the map shift, polygons, ground, facing and look seeds | this branch | Every weekly place is a simulation object; the layout seed changes only the drawing; feed validates |
| 3. One identity everywhere (ids, appearance recipe in the feed) | this branch, after step 2 | Same id, palette, household across 10 years and all tiers |
| 4. Day plans with durations, travel and interruptions + coherence invariant | village thread | Zero conflicts over 30 years and 3 seeds; routines differ by person and season; independence digest still matches |
| 5. Population rendering tiers, `main.gd` split | this branch | Bench 150 villagers + 5,000 extras; tier changes keep position and palette |
| 6. Recognisable over time: follow anyone, cards into their life, chronicle causes | this branch | Stranger test on a cottar, a villein and the smith |
