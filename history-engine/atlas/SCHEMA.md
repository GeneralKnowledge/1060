# World Events Atlas: master event schema (v0.1)

The Atlas is the History Engine's record of *what happened, who took part,
what it needed, what caused it and what it changed*, worldwide and from
antiquity to 1900. It is part of the Historical Knowledge layer: it feeds the
engine as evidence, never as instructions.

Four rules hold everywhere:

1. Every claim carries an **evidence status**: `verified`, `corroborated`,
   `inferred`, `unknown` or `generated`.
2. Filling a gap never declares it true. A filled field keeps the status and
   the source that filled it.
3. Competing versions are kept side by side (`alternatives`), not resolved
   silently.
4. A **recorded outcome** (who held the field, what a treaty said) is kept
   apart from a **debated interpretation** (was it decisive, did it cause the
   fall). Counterfactuals live only in `hypotheses.toml`, never as events.

## Files

| File | What |
|---|---|
| `catalogue/*.toml` | Hand-curated events, one file per era. The source of truth. |
| `hypotheses.toml` | Explicit counterfactual hypotheses ("what if"), linked to real events. Never history. |
| `wikidata_links.json` | Event id to Wikidata QID, and whether Wikidata's date agrees. Identifiers only. |
| `atlas/` (Python) | Loader, validator, causal queries, engine bridge, Wikidata matcher, coverage report. |

No third-party source data is committed. Enrichment output goes to `build/`
(ignored by git).

## Event record

```toml
[[event]]
id = "gaugamela"                       # unique slug, stable forever
name = "Battle of Gaugamela"
aka = ["Battle of Arbela"]             # alternative names
family = "battle"                      # one of the 14 families below
sub = "field_battle"                   # free subcategory
start = "-331-10-01"                   # ISO-like; negative = BCE, no year 0
end = "-331-10-01"                     # optional; same format
circa = false                          # true = date itself is approximate
region = ["middle_east"]               # macro-regions below
place = "Gaugamela, near Erbil"        # free text until linked to a gazetteer
enwiki = "Battle_of_Gaugamela"         # used to find the Wikidata item
tier = 1                               # 1 = world turning point, 2 = major, 3 = notable
sides = [["p:macedon", "c:alexander_the_great"], ["p:achaemenid_empire", "c:darius_iii"]]
actors = []                            # non-conflict participants
winner = 0                             # index into sides; "inconclusive"; omit if n/a
causes = ["issus:enabling", "conquest_of_egypt_alexander:enabling"]
factors = ["Persian army rebuilt after Issus"]   # structural causes that are not events
resources = ["Macedonian phalanx", "Companion cavalry", "scythed chariots"]
outcome = "Persian army routed; Darius flees east."            # recorded outcome
consequences = ["End of Achaemenid field resistance", "Babylon and Susa surrender"]
debated = ["Army sizes: ancient figures for the Persian army are not credible"]
status = "inferred"                    # evidence status of this record (see below)
sources = ["curator"]                  # where the record came from
alternatives = []                      # competing versions: [{field, value, source, status}]
```

### Dates

- Format `Y`, `Y-MM` or `Y-MM-DD`; the precision is the number of parts.
- Years are historical: `-331` is 331 BCE, there is no year 0. Dates are as
  conventionally given (Julian calendar before 1582 in Western Europe).
- `circa = true` marks an approximate date; `span = N` widens it to plus or minus N years.

### Participants

Entities are references, not copies: `kind:slug`.

| Prefix | Entity kind (world model) |
|---|---|
| `p:` | Political entity (kingdom, empire, republic, city-state, confederation) |
| `c:` | Character (a person) |
| `d:` | Dynasty or house |
| `g:` | Cultural or social group (a people, a class, a migrating population) |
| `i:` | Institution (church, order, company, guild, assembly) |
| `r:` | Religious community or faith |

Polity slugs follow the engine's Cliopatria-derived style (`kingdom_of_england`).
`sides` lists the opposing coalitions of a conflict; `actors` lists everyone
else. Reconciling these slugs to Wikidata items and engine polities is a later
step (the entity registry).

### Families (14)

| Family | Covers |
|---|---|
| `battle` | Battles and sieges |
| `campaign` | Invasions, campaigns and wars as wholes |
| `revolution` | Political revolutions and coups |
| `state_formation` | Unification, founding, rise of a state |
| `state_fragmentation` | Partition, collapse, fall |
| `succession` | Succession crises, dynastic change |
| `religious` | Religious transformations, conversions, schisms |
| `migration` | Migrations, settlement, diasporas |
| `disaster` | Pandemics, famines, eruptions, earthquakes, climate shocks |
| `economic` | Trade systems, fiscal and economic transformations |
| `technology` | Technological turning points |
| `exploration` | Voyages and expeditions |
| `social` | Revolts, abolition, labour and social change |
| `treaty` | Treaties, settlements, diplomacy |

### Regions

`british_isles`, `europe_west`, `europe_central`, `europe_east`,
`europe_north`, `mediterranean`, `balkans_anatolia`, `middle_east`, `iran`,
`central_asia_steppe`, `south_asia`, `china`, `japan_korea`,
`southeast_asia`, `africa_north`, `africa_west`, `africa_east`,
`africa_central_south`, `americas_north`, `americas_meso`, `americas_andes`,
`americas_south`, `oceania`, `global`.

### Causal links

`causes` points at other Atlas events as `event_id:link`. The link type says
what the engine may do with it when the cause is changed:

| Link | Meaning | Engine anchor type |
|---|---|---|
| `necessary` | Without the cause the event could not happen as recorded | hard: released if the cause did not happen |
| `triggering` | The immediate spark; the pressure could find another spark | conditional: may still happen, later or differently |
| `enabling` | Provided a capability or precondition (roads, an army, a treaty) | pressure |
| `contributing` | Made the event more likely | pressure |

Every causal link is an **interpretation**, so it is `inferred` unless a cited
historian's argument backs it. A cause must start no later than its effect.
`factors` holds causes that are conditions, not events (climate, fiscal
strain); the Atlas will turn the important ones into events or world-state
variables over time.

### Evidence status of a record

Statuses are kept per claim where it matters:

| Claim | How its status is set today |
|---|---|
| Event happened, and its date | `inferred` from the curator. Wikidata agreement is recorded in `wikidata_links.json` as a check, not as corroboration: the curator's knowledge and Wikidata both rest largely on Wikipedia, so they are not independent (the engine requires different `root_source`s) |
| Recorded outcome | `inferred` until a cited source states it |
| Causal links | `inferred` (interpretations) |
| Numbers (army sizes, deaths) | not recorded unless a source is cited; ancient figures default to `unknown` |
| Anything the simulation fills | `generated`, never merged into the catalogue |

`verified` is reserved for claims tied to a cited primary or scholarly source.
The first catalogue cites none, so it holds no `verified` claims. "curator"
means the record was written from general historical knowledge by the Atlas
thread (Claude), which is a starting point, not a source.

## Hypotheses (counterfactuals)

```toml
[[hypothesis]]
id = "h_no_ogedei_death_1241"
about = ["mohi", "death_of_ogedei"]          # real events it changes
change = "Ögedei lives past 1241; the western campaign is not recalled."
claim = "Mongol armies reach the Holy Roman Empire's heartland by 1243."
test = "Release the anchors that depend on death_of_ogedei and let the free simulation run."
status = "generated"
```

A hypothesis is a question for the engine. It is never shown as history.

## Bridge to the History Engine

`atlas.bridge.to_overlay()` writes the engine's overlay format
(`history_engine/chains/*.json`, read by `anchors.apply_overlay`). Each event
becomes an anchor `atlas:<event id>` with `year` = start year, `kind` =
`battle` or `event`, and `requires` = its causal links as
`{anchor, type, basis: "inferred", note}`. The engine puts necessary and
triggering links in `requires` (losing one releases the anchor) and
contributing and enabling links in `soft` (losing one marks it weakened).
`alive` and `persons` stay empty until participants are reconciled to
`wd:Q…` and `clio:` ids. The engine thread owns the anchor contract
(`history-engine/docs/world-schema.md`).

## Review additions (2026-12-19, second review)

### Causal link records (`links.toml`)

Every cause listed in the catalogue has one record: `type`, `kind`, `strength`
(0-1), `confidence` (high/medium/low), `scope` (participants it acts through),
`mechanism`, `alternatives` and `counterfactual` (definitional / hypothesised /
tested). A hard link (necessary, triggering) is allowed only for definitional
kinds: `part_of` (an episode of the cause), `actor_exists` (an act of a state,
movement or person the cause created), `ends` (the settlement of the cause) and
`response` (a direct answer to it). Anything that is one pathway among several
is `precondition` or `pressure` and stays soft. The first review kept 81 of 127
hard links and made 46 soft (for example the loss of Normandy to Magna Carta is
now contributing, 0.5, with baronial resistance as the alternative).

### Pressure

`pressure(root)` gives each later event `P = prod(C_i * S_i) * exp(-lambda * d)`
along the strongest path (C = confidence weight 0.9/0.7/0.4, S = strength,
d = links). It is meant to shift simulation odds and never to trigger an event.
lambda = 0.3 is a placeholder, to be fitted on the training periods only.

### People, roles and actions

`Event.roles` lists each person with a role (commander, founder, claimant,
signatory, ...) and `needed`. A needed person *is* the event (their own act:
a coup, a founding, a voyage); their death releases it. Everyone else holds a
role someone else could fill; their death vacates the role and the event can
still happen. Default: the first person in `actors` of a personal family;
`needs = [...]` overrides it (8 broad movements set `needs = []`).

### Applicable consequences (`effects.toml`)

`consequences` stays descriptive. `effects.toml` lists typed world-state changes
(territory, polity_created/ended, ruler, union, claim, population, trade_route,
...), each with `applies = yes | later` and an evidence status. Only these may
ever be applied, and only through engine mechanics.

### Places (`places.json`)

Locations are their own records (`loc:wd:Q…` or `loc:atlas:<event>`), with
names, a point, a Pleiades id where matched, and dated `control` spans from
Cliopatria shapes containing the point (status inferred). A place passes
between polities; Hastings is English in 1065 and Norman in 1066. Atlas `p:`
polities join Cliopatria by Wikidata id, so with an engine world the bridge sets
`alive`: ending a state releases the events it takes part in.

### Evidence, rules, evaluation (`evaluation.toml`)

Evidence (catalogue, links, effects, entities, places), rules (engine
mechanics and parameters) and evaluation (held-out periods 600-900 and
1600-1900) are separate. `python -m atlas split` writes a training view with
held-out events and every link touching them removed, and the held-out events
with outcomes. Scoring uses outcomes, not the curator's links, so a fitted
simulation is not graded on our own causal readings.
