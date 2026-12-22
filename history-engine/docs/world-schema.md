# World-state schema and event contract (draft 1)

One world, four components. This page fixes the names that cross between
them so that new systems plug in without redesigning the rest. It is a draft:
the parts marked *implemented* exist in this package, the rest is the contract
the next milestones build to.

## Components

| Component | Owns | Reads | Writes |
|---|---|---|---|
| Historical Knowledge Base (`kb.py`, implemented) | Entities, statements, evidence, identity links | Sources | Statements |
| World Model | The current state of every entity at a moment | Knowledge base (initial state), events | Nothing by itself: state changes only by applying events |
| Simulation Core | Rules, scheduler, decisions | World Model | Events with status `generated` |
| Historical Engine (`anchors.py`, `engine.py`, implemented for replay and branching) | Anchors, pressures, interventions, timelines | Knowledge base, World Model | Events with status `recorded` or `alternative`, releases |
| World Explorer | Map, chronicle, coverage, explanations | Everything | Interventions only |

Rule: the knowledge base is evidence, not instructions. Only the Historical
Engine turns a statement into an anchor, and only statements from independent
sources may become anchors.

## Entities

Every entity has `id`, `type`, `name` and free attributes. Ids carry their
origin as a prefix (`wd:Q37594`, `clio:kingdom_of_england`, `ck3:k_england`).
Two ids for the same thing are joined by a `same_as` statement, never merged.

Types: `location`, `territory`, `settlement`, `population`, `character`,
`dynasty`, `institution`, `political_entity`, `government`, `title`,
`economic_organisation`, `military_organisation`, `cultural_group`,
`religious_organisation`. (Implemented so far: character, dynasty,
political_entity, title, territory, settlement, institution, cultural_group,
religious_organisation.)

A title is not a polity and a polity is not a territory. They are linked by
dated statements (`same_realm_as`, `part_of`, `controls`), many-to-many.

## Statements (the common record)

| Field | Meaning |
|---|---|
| `subject`, `predicate`, `object` | What is claimed |
| `valid_from`, `valid_to` | When it was true, as (year, month, day); 0 = unknown part |
| `resolution`, `to_resolution` | Precision of each date separately: day, year, decade, century, interval, placeholder |
| `observed` | When the source recorded it |
| `calendar` | Calendar note where it matters (Julian, year starting 25 March) |
| `location`, `spatial_resolution` | Coordinates, cell or geometry reference, and its own precision |
| `source` | Source id; the source carries `licence`, `evidence_type`, `independent`, `visibility`, `root_source` |
| `status` | verified, corroborated, inferred, unknown, generated |
| `confidence` | high, medium, low, disputed |
| `derived_from` | For inferred or generated values: model, inputs, assumptions |
| `note`, `data` | Free text and predicate-specific values |

Rules that the code enforces:

- A statement from a non-independent source (a game or mod) can never be
  `verified` or `corroborated`.
- Corroboration is decided by the source-independence graph (`kb.support`).
  Each source may list what it transcribes, cites or copies (`derives_from`,
  or the older `root_source`); a statement may name the specific witnesses it
  rests on in `data.attested`. Following those links gives each record its
  roots. Records sharing any root are one group and count once, so three
  databases repeating one charter are one piece of evidence.
- Sources have an evidence class: `contemporary_document`, `archaeology`,
  `later_chronicle`, `modern_scholarship`, `database`, `tradition`, `game`,
  `derived`, `unknown`. Only the first four can establish a fact. Two
  databases that do not state their sources agreeing is a consistency check,
  not corroboration. `support()` reports records, groups, repeats, roots with
  their classes, unstated roots and whether a database rests on a database.
- A statement is corroborated when two or more groups with no shared root
  each rest on an establishing class.
- Sources marked `visibility = private` are left out of public exports, along
  with every statement and identity link that rests on them.
- Precision is per field. A precise location never implies a precise date.
- Conflicting statements are all kept. Choosing between them is a view, not an edit.

Gridded layers (climate, soil, land cover) are not statements. They are
registered as a layer (source, grid, period, variable, resolution, licence)
and sampled by cell.

## Anchors, links and pressures

| Kind | Example | Behaviour |
|---|---|---|
| Hard anchor | A documented death | Replays unless an intervention reaches it |
| Conditional anchor | A succession, a war that needs a claim | Released when a necessary condition fails |
| Pressure | A region's tendency to fragment | Carried through every timeline; influences the simulation, forces nothing |

Anchor fields: `id`, `year`, `kind`, `subject`, `requires`, `soft`, `alive`
(political entities that must exist), `persons` (people who must be alive),
`tier`, `evidence`, `data`.

Causal links have a type and a basis:

| Type | Effect when the cause is lost |
|---|---|
| `necessary`, `triggering` | The dependent anchor is released |
| `contributing`, `enabling` | The dependent anchor still fires and is marked weakened |

Basis is `documented` (sources state the connection) or `inferred` (our
reading). Probabilistic links are not implemented; a `strength` field on a
link is reserved for them.

### Roles

An overlay anchor may carry `roles`, either at the top level or under `data`
(the Atlas export uses `data.roles`):

```json
{"person": "wd:Q517", "role": "commander", "needed": false}
```

A person with `needed: true` *is* the event (their own act); they are added to
the anchor's `persons`, so their death releases it. Anyone else holds a role
someone else could fill. If that person is dead when the anchor fires, the
event still happens, the chronicle entry lists the role under `vacated_roles`
with the cause of the death, and `Result.vacated` and `compare()`'s
`roles_vacated` report it. The engine does not yet choose who fills the role.
People are keyed by bare Wikidata id; `wd:Q...` is accepted and stripped.
Everything else under an overlay anchor's `data` is kept on the anchor.

## Events (what every component emits and consumes)

```
{ id, time: {year, month?, day?, resolution},
  kind, subject, participants: [entity ids],
  status: recorded | alternative | generated,
  cause: [event or intervention ids], weakened_by: [ids],
  changes: [ {entity, field, from, to} ],
  tier, evidence, text }
```

- `recorded`: an anchor fired. `alternative`: a direct result of an
  intervention. `generated`: produced by simulation rules.
- Every event names its causes, so any outcome can be walked back to either
  the record, an intervention or a rule. This is what "the world explains
  itself" rests on.
- State changes happen only through `changes`. A subsystem never edits
  another subsystem's state directly.
- (Implemented today: id, year, kind, subject, entities, status, cause, tier,
  evidence, text. Not yet: `changes`, sub-year time, `generated`.)

## Geography and tactical terrain

Geography is world data: `places[id] = {lon, lat, biomes: {biome: share},
relief: {flat|rolling|steep: share}, river, coastal, basis}` with biome
properties (`cover` open|broken|dense, `wet` dry|wet) in the same file and one
evidence status for the file. `Geography.sites(place)` returns physical sites
`{biome, cover, wet, relief, water, share}`. Tactical terrain belongs to a
military content pack: each terrain has `where`, the site properties it
applies to. Battle events carry `ground = {basis: geography|regional_weights,
place, biome, relief, cover, wet, water, described, evidence}`.

## Cohorts

When armies are raised from settlements, a generated battle event carries, for
each side under `changes[0].raised[side]`:

- `cohorts`: `{id, settlement, polity, raised_year, raised_month, unit_type,
  levy, holder, men, members, leader, stand_in}`. A cohort is the men one
  settlement sends under one obligation as one troop type. `members` and
  `leader` are left empty for whoever tracks named people.
- `outcomes`: `{cohort, battle (chronicle id), present, loss_share, killed,
  wounded, fled, morale_end, routed, ground}`. Named members' fates can be
  rolled from these shares and traced to the battle id.
- `losses_by_settlement`, `by_levy`, `units`, `too_poor_to_arm`.

## Travel

`travel.Travel(graph, world)` answers how long a messenger, traveller or army
takes between two places. Given a transport graph (a `routes.Graph` object or
plain nodes and edges) it follows the fastest open route for the month and
reports `basis: routes`; with none it uses a straight line at a placeholder
speed and reports `basis: straight_line`; a cut route reports `no_route`.
News (`news.reaching`) and army distance and supply (`Succession(travel=...)`)
both go through it, so results built on the placeholder can be told apart from
results built on routes.

## Scheduler

Subsystems register an update period (day, month, season, year, decade) and a
scope. The core advances one shared clock and calls what is due; quiet regions
are skipped. Not implemented: the engine steps by year.

## Timelines

A timeline is the baseline record plus an ordered list of interventions.
Unaffected anchors stay pinned; released anchors hand their region and
entities to the Simulation Core. Not implemented: the hand-over. Today a
released region simply stops.

## People & Journeys (agreed with the People & Journeys thread, 2026-12-19)

Additive; nothing above changes. Implemented in `history_engine/people/`.

| Addition | Shape |
|---|---|
| Entity type `group` | A set of people with changing membership. Membership is `member_of` (person -> group), dated, `data` {role, joined_how, left_how}. A group may name a `leader`. |
| Entity type `location` | lon, lat, `precision_km`, region |
| Participation | `participated_in` (person -> event), `data.role` in took_part, commanded, ordered, carried_out, witnessed, heard_later, victim, named_absent. Events may carry an optional `roles: {entity: role}` beside `participants`; consumers that do not know it ignore it. Participation never implies causation: `cause` stays the causal chain. |
| Journeys | `located_at` (person -> location), dated, with `resolution`, `spatial_resolution` and `data.uncertainty_days`. A `with` span makes a person follow another's recorded journey (marching with the army); their own stays override it. |
| Relationships | dated `kin` (data.kind parent, spouse, sibling), `friend`, `rival`, `ally`, `enemy`, `follower_of`, `serves`, `tutor` |
| Evidence types | `Source.evidence_type` adds historical_narrative, inscription, archaeology, letter, curator, religious_text, tradition (`kb.EVIDENCE_TYPES`). A statement resting only on religious_text or tradition can never be verified or corroborated (`KB.say` enforces it, like the game-data rule). |
| Attestation label | Derived on demand from the cited sources' kinds and roots: independent historical sources (two or more roots), a single historical tradition, recorded in religious texts (with the number of independent strands), later tradition, curator's inference, unknown, generated. It is a view beside `status`, never stored as a status. |
| Persons | `origin` historical or generated. Ids persist across timelines; a person can be born in one timeline and not another (`born.requires`). |
| Knowledge | `knows` (person learned event at date, how: took part, witnessed, messenger). Alternate timelines act on it: people act only on what has reached them. |

Engine use: life events are an overlay (`people.timeline.overlay`) run by
`engine.run` unchanged, in month units (unit = astronomical year * 12 +
month - 1), so BCE dates and month order work. The agent layer plugs in
through the sim interface (attach, vacancy, released, supersedes, step).
