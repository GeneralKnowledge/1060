# History engine

A self-running history of the world that replays what is recorded when left
alone and produces an alternative history when something is changed. This is
the first slice: Europe, 1000 to 1499, replay and branching only.

## How it works

Recorded facts become **anchors**: a polity appears, its borders change, it
ends, a ruler's reign starts or ends, a union or alliance starts or ends. Each
anchor lists what it requires (earlier anchors) and which polities must exist.

- **Untouched run:** every anchor's conditions hold, so every anchor fires and
  the chronicle is the recorded history.
- **Changed run:** an intervention (block one recorded event, end a polity, end
  a reign early) breaks some conditions. Those anchors are *released*: they do
  not happen, and each one records why, in a chain that leads back to the
  intervention. Everything that does not depend on the change still happens
  exactly as recorded.

## Run it

```bash
python -m history_engine build      # downloads sources into data_cache/, writes build/world.json (about a minute)
python -m history_engine replay --polity kingdom_of_england
python -m history_engine find byzantine
python -m history_engine branch --kind end_polity --target byzantine_empire --year 1100 --show 20
python -m history_engine branch --kind block --target latin_empire:start:1206 --year 1206
python -m history_engine baseline   # compare with the frozen 4,720-anchor build
python -m pytest -q
```

No dependencies beyond Python 3.11 and git. `build` needs network access to
github.com and query.wikidata.org.

## Sources

| Source | Used for | Licence |
|---|---|---|
| [Cliopatria](https://github.com/Seshat-Global-History-Databank/cliopatria) v0.2.2 | polities, dated borders (area and centroid only for now), unions and alliances | CC BY 4.0 |
| [Wikidata](https://www.wikidata.org) | rulers with dated reigns | CC0 |
| [InvaderGIS](https://github.com/g-lanza/InvaderGIS) | succession and fragmentation links between polities | data CC BY-NC 4.0, all records marked draft |

No source data is committed here. `data_cache/` and `build/` are ignored by git.

## Results on the real data (2026-12-19)

- 302 polities, 39,061 polity-years, 4,720 anchors (3,969 hard, 751 conditional).
  This build is the **frozen baseline**: `baseline/europe-1000-1499.json` holds
  its hash and measures, and `python -m history_engine baseline` fails if a
  later build differs. Data improvements are added on top and compared with it.
- Untouched replay: 4,720 of 4,720 anchors fire, none released.
- 600 random single changes: 421 applied, and in all 421 every released anchor
  traces back to the change, nothing before the change differs, and every event
  that still happens is identical to the record.
- Rulers cover 11,280 of 39,061 polity-years (29%). 44 cause links between polities.

These tests show the release mechanism respects the dependency graph. They do
not show the graph contains the dependencies history really had.

## Knowledge base and enrichment (England and Wales)

`kb.py` holds entities and statements with source, validity dates, resolution
and an evidence status (verified, corroborated, inferred, unknown, generated).
`enrich` reconciles a local copy of Crusader Kings III history files with the
independent record:

```bash
python -m history_engine enrich --ck3 /path/to/game    # folder containing history/ and common/
python -m history_engine coverage
```

The game files are Paradox's. They are read from a folder you already have,
marked `independent = False` and `visibility = private`, can never be given
the status verified or corroborated, and are left out of the public export.
Nothing from them is committed here.

Measured on game version 1.21.2, 1000 to 1499, titles under `k_england` and `k_wales`:

- 68 titles, 815 holder records, 372 distinct holders. 216 holders match a
  person in the independent set (19,483 people on Wikidata with an Oxford DNB,
  Dictionary of Welsh Biography or The Peerage entry); 156 do not.
- The English crown agrees with the independent ruler list in 308 of 309
  comparable years. The game has no holder for 122 years after 1377.
- Where both records name a parent of a matched person: 288 agree, 22 differ.
- 297 of 815 holder records start on 1 January, the files' placeholder date.
- Ruler coverage of the 12 regional polities: 36% of polity-years from the
  independent record; 61% if game holders who are independently attested
  people are accepted as proposals; 75% with game-only proposals; 25% nothing.
- Title to polity mapping is by year and many-to-many: 459 dated links, 64 of
  68 titles map to more than one polity over time.

## A causal chain: 1066

`chains/england_1066.json` adds nine anchors and seven extra conditions on top
of the baseline: Edward's death, Harold's accession, two rival claims, two
invasions, two battles, two deaths. Each link is marked documented or
inferred, and necessary or contributing.

```bash
python -m history_engine chain --kill Q130005 --year 1060 --why norman_england:start:1072
```

- Untouched, all 4,729 anchors fire.
- Edward dies in 1060: 94 recorded events do not happen across England,
  Normandy, Norman England and Norway, each traced to the change.
- William dies in 1060: the Norman conquest is released, the Norwegian
  invasion still happens.
- Harald Hardrada dies in 1060: Stamford Bridge is released; Hastings still
  happens and is marked weakened, because that link is only contributing.

## A self-running England (first piece of the free simulation)

`sim.py` takes a realm over when its rulership leaves the record. It finds
claimants (kin of the last ruler, relatives by marriage, anyone with a
standing interest), has the realm choose one, lets passed-over rulers invade,
resolves the wars, lets neighbours take land meanwhile, and carries on through
later deaths. Every generated event names its causes.

```bash
python -m history_engine selfrun --kill Q130005 --year 1060 --seeds 200 --show 0
python -m history_engine selfrun --block kingdom_of_england:reign:Q159597:1066:start --year 1066 --seeds 200
```

Scope: England, Normandy and Norway, run to 1100. Family data is 1,661 people
from Wikidata (CC0, committed as `chains/england_1066_people.json`). Six
pressures in the chain file give local power and standing claims; the facts
behind them are documented and the numbers are ours.

Armies come from people, not area (version 1). The defender raises a levy
from its estimated population, scaled by how many magnates turn out for this
ruler and reduced for a large realm that cannot concentrate. The attacker
raises an expedition scaled by its interest and reduced by distance. Losses
carry into the next battle that year. A beaten defender is killed, deposed or
buys peace with land; a beaten attacker is killed or withdraws under a truce.
Population estimates, with source and assumptions, are in
`data/population_estimates.json` and are labelled inferred, never recorded.

Results over 200 seeds, the real 1066 with Harold's accession left open, king
of England in 1067:

| Strength model | Harold | William | Hardrada | Someone else |
|---|---|---|---|---|
| Version 0, square root of area | 114 | 9 | 76 | 1 |
| Version 1, population and mobilisation | 90 | 98 | 5 | 7 |

Harold is the first choice in 180 of 200 runs under both. No run in either has
a dead ruler, an empty throne, or an event that cannot be traced to the
change. With the simulation attached and nothing changed, it generates nothing.

The rates were set before the runs and not adjusted afterwards. Changing each
by a third either way moves William between 67 and 119 of 200; Hardrada stays
at 12 or fewer.

Army sizes the model produces, against historians' ranges:

| | Model (median) | Historians |
|---|---|---|
| William's expedition | 5,600 | 7,000 to 12,000 |
| Harold's army | 4,300 | 5,000 to 13,000 |
| Hardrada's expedition | 800 | perhaps 7,500 to 15,000 |

So the armies are the right order for England and Normandy and far too small
for Norway: a levy drawn only from Norway's own 200,000 people cannot produce
the fleet he brought. Allies, hired men and ship levies are not modelled.

## Battles fought in rounds (version 2)

`military.py` replaces the single roll on army totals. Mobilisation is
unchanged; what changes is how the two armies fight. Nothing about a period or
a culture is in the code: unit types, the counter table, tactics, terrains,
army compositions and every rule constant come from a content pack
(`packs/nw_europe_1000_1100.json`). A pack for another period needs no code,
and a test fights a battle from a made-up two-unit pack to prove it.

Each round, each side deals damage D = B x R x T x C x S:

- **B**, the troops that can reach the enemy: attack by unit type, weighted
  by the counter table against the enemy's mix, limited by the terrain's
  frontage. Archers shoot over the line; cavalry can reach troops behind it.
- **R**, two dice. A 7 counts as 1.0 and each pip is a tenth.
- **T**, this side's tactic against the other's, and how well it suits the
  troops. Commanders choose by troops and boldness; skill is the chance of
  reading the enemy's last move and answering it.
- **C**, commander skill, worth up to 20% either way.
- **S**, supply: distance from home for the attacker, earlier battles this
  year for the defender.

The defender picks the ground, and a better commander finds better ground.
Casualties lower morale, a morale test with one die decides when an army
breaks, a broken army is pursued (worst by cavalry), and a battle nobody
breaks in is indecisive. The beaten commander may die, more likely in a
bloody defeat and if bold. Every round is stored on the battle event: tactic,
dice, the five factors, losses and morale for both sides.

```bash
python -m history_engine battle                      # unit against unit
python -m history_engine battle --attacker norman --defender anglo_saxon --terrain hill --show 3
python -m history_engine selfrun --block kingdom_of_england:reign:Q159597:1066:start --year 1066 --seeds 200
python -m history_engine selfrun ... --strength population    # version 1, for comparison
```

The pack has four unit types: household infantry, levy spearmen, archers and
mounted knights. All their numbers are design values, not historical combat
statistics, and none was fitted to a recorded battle. How much each thing
matters, from 200 to 400 battles per cell between otherwise equal armies:

| Change to the attacker | Attacker wins |
|---|---|
| Nothing (even fight) | 53% |
| 10% more men | 68% |
| 20% more men | 78% |
| 50% more men | 96% |
| Twice the men | 100% |
| Commander skill 0.2 instead of 0.5 | 28% |
| Commander skill 0.8 instead of 0.5 | 74% |
| Supply 0.85 instead of 1 | 25% |

Counters, tested by swapping 30% of a levy army for one unit type (row
attacks column, open ground):

| | + household infantry | + archers | + knights |
|---|---|---|---|
| + household infantry | 49% | 63% | 88% |
| + archers | 40% | 53% | 38% |
| + knights | 10% | 58% | 52% |

Infantry stops knights and knights ride down archers. Archers beat household
infantry only where the ground is narrow (96% in marsh, 44% against 22% on a
ridge), and knights are close to useless in marsh. So the triangle is not
clean on open ground: household infantry is the best all-round addition
there.

Commander profiles for seven people are in
`chains/england_1066_commanders.json`: the facts in each note are documented,
the numbers are the curator's judgement and labelled inferred. Anyone else
gets a middling generated profile.

The real 1066 again, 200 seeds, king of England in 1067:

| Model | Harold | William | Hardrada | Someone else |
|---|---|---|---|---|
| Version 1, one roll on totals | 90 | 98 | 5 | 7 |
| Version 2, battles in rounds | 41 | 155 | 0 | 4 |
| Version 2, English troops rated the same as Norman | 111 | 82 | 0 | 7 |
| Version 2, twice the housecarl share | 45 | 151 | 0 | 4 |

With Edward dying in 1060 instead: Harold 48, William 151, someone else 1.
No run has a coherence problem or an untraceable event, an untouched world
still generates nothing, and the frozen baseline is identical.

What this shows, and its weakness: William beats Harold in 178 of 180 battles
between them, and Harold's 41 are runs where he loses and buys peace with
land. That is too certain. It comes from the pack, not the dice: William has
5,600 men against 4,300, and the pack rates a mixed Norman army well above a
mostly levy English one. Rating the two armies alike gives Harold the edge
(third row). The values were set before the 1066 runs and not changed after.
Hardrada still arrives with 800 men and always loses, for the reason above.

Not in yet: wealth and treasury, ships, allies, sieges, weather, losses
reducing population, the winner's commander dying, Wales as an actor, vassals
as individuals bringing their own troops, a conquered realm changing its army,
marriages and births invented by the simulation, and any change to a realm's
shape beyond its area.

See `docs/world-schema.md` for the shared schema and event contract.

## Outside sources through the evidence adapter

`history_engine/evidence.py` is the one way in for outside sources. Each source has an adapter
(`history_engine/sources/`) that registers its source chain (original witness, the editions and
databases that copy it), then turns each record into a statement that keeps the source's own record
id, the wording or transcription reference, date precision and calendar, documented or inferred
status (with the derivation), and competing readings. Each load reports which readiness dimensions
and regions it improves and whether its evidence is independent; a root shared by several
databases counts once.

    python3 -m history_engine evidence --fetch          # Domesday + Gough Map into build/evidence/

Results (2026-12-20): Domesday (Hull Domesday Project via Hotham 2026, Zenodo 25133458,
CC BY-NC-SA) gives 14,334 places and 169,632 statements (155,386 documented, 14,246 inferred:
place identifications and dwelling estimates), one root (Domesday Book). The Gough Map
(Oksanen and Brookes 2024 via Hotham 2026, Zenodo 24043678, CC BY 4.0) gives 179 way stations,
188 red-line routes with written miles and road km, and 455 traced road segments; its
`travel_graph.json` loads straight into `travel.Travel` (London to York 424 km, 9 days).
Raw files stay in `data_cache/`, outputs in `build/`; neither is committed.

The map dates every route to about 1360. In `travel_graph.json` a route gets `from_year: 1360`
unless at least 80% of its road km has Roman or pre-Domesday evidence (65 of 188 routes); the
travel code skips an edge for journeys before its `from_year`, so the 1360 network is not used
as if it existed in 1066. Domesday holders are names only, not yet matched to identified people.

People of Medieval Scotland (PoMS RDF dump, May 2020, CC BY-NC 4.0; needs `pip install
pyoxigraph`): 29,771 entities (22,527 people and institutions, 4,539 places, 2,703 titles) and
250,860 statements: titles held (57,892), relationships (25,664), 18,149 transactions with
participants and possessions, 105,834 person-in-transaction roles, places. Each keeps the PoMS
factoid id, the document (traditional reference, language) and the original wording. A
transaction the document only mentions has only an end date (it happened by then). A title's date
is the date of the document that names the person with it, which can be after their death.

`--source markets`: Letters, Gazetteer of Markets and Fairs in England and Wales to 1516 (CMH/IHR;
all rights reserved, private use only, so registered as a private source; needs `pyproj`). 1,957
places (1,791 located from their grid references), 1,998 markets and 2,359 fairs with basis,
market day, grant date and the cited roll entry. Grants dated to the day are verified (a grant is a
licence, not proof the market was held); prescriptive or first-recorded ones are inferred. Market
grants peak 1200-1349 (1,589 of 1,998).

`--source inland`: Oksanen, Inland Navigation in England and Wales before 1348 (ADS 2019,
CC BY 4.0; needs `pyshp` and `pyproj`). The ADS site blocks automated downloads, so the four
shapefile zips are downloaded by hand into `data_cache/inlandnav/`. 652 navigable segments
(4,320 km with direct or bulk-shipment evidence, 1,160 km inferred from place-names), 249 heads
of navigation with last use and obstructions, 65 river-traffic place-names. Exports
`river_graph.json` (mode river, evidence period 1000-1348) and, with Gough built first,
`travel_graph_combined.json` with transfers of up to 5 km between landings and way stations
(London to York about 1360: 7 days, 351 km by road and river). Boats go the same speed up and
down stream for now, and there are no sea or estuary links yet.

`--source analogue` fills places that have no economic record (PoMS places in Scotland and the
north, or any `--at name:lon:lat`, such as a Norman village) from the 25 nearest rural Domesday
places: median as value, 10th to 90th percentile as range, status inferred, confidence low,
labelled "borrowed from England in 1086, not a record of this place", with donors and distance.
It adds no independent evidence and never overrides a documented value. Most Scottish places are
over 100 km from any donor (and northern donors include land wasted in 1069-70), so treat these as
placeholders until a local source exists.

## What is not built

- **Gaps are filled only where the simulation has scope.** Today that is the
  succession and war rules above, for England, Normandy and Norway around
  1066. Everywhere else a removed polity or ruler still just stops.
- **Few cause links.** Most polities depend only on their own past, so most
  changes stay local. Wars, battles, marriages and inheritance are not in yet.
- **No geometry.** Borders are kept as an area and a centroid; there is no map.
- Replaying the same record it was built from is a consistency check, not a
  prediction. The scored test is predicting held-out centuries, which needs the
  free simulation first.
