# England–Normandy economic and mobility slice

Two layers that the simulation reads and other parts act on:

- `history_engine/routes.py` is the transport graph: places, and roads, rivers, coastal routes and sea crossings between them.
- `history_engine/settlements.py` holds settlements, manors and households: land, oxen, grain, rents, debts and obligations.

Neither layer decides anything. People & Journeys turns the household signals into choices and calls `Economy.apply`. The engine moves armies and news over the graph with `travel.Travel`.

## Transport graph

The curated seed has 65 places and 100 edges: Roman roads, documented 1066 movements, Channel and North Sea crossings, and rivers. Every edge is inferred and states its basis.

The Gough Map (c.1360) merges in from the evidence adapter with `Graph.add_gough(build/evidence/gough/travel_graph.json)`:

- 179 stations: 28 snap to places already in the graph and 151 are added.
- 188 roads, giving 216 places and 288 edges in total.
- The adapter dates each road. 65 roads whose line is mostly Roman or pre-Domesday are open in every year (inferred, medium confidence). The other 123 open from 1360 (low confidence). For 1066, only the 65 early roads are used.
- Each road keeps the km along the traced line and its record id.

An edge carries its mode, km, basis, source, status, confidence, validity years, capacity, risk and cost. The caller can close edges.

Navigable rivers before 1348 merge in with `Graph.add_rivers(river_graph.json, records=records.jsonl)` (Oksanen, ADS). That gives 800 river points and 636 recorded navigable stretches. Each stretch keeps its class: direct evidence, known bulk traffic, or indirect evidence (low confidence). Added here, all inferred:
- 99 junctions, where a river ends within 3 km of another navigable stretch. These join 168 fragments into 109 river systems.
- Transfer links from each existing place to up to two river systems within 5 km.
- 19 estuary links from a system's seaward end to a coastal place within 12 km.
- A reach for every stretch, by its position on the river:
  - tidal: within 25 km of the mouth;
  - upper: the top fifth, or indirect evidence;
  - middle: everything else.

The reach decides, per stretch:

| Reach | Upstream speed (share of downstream) | Vessels | Season |
|---|---|---|---|
| tidal | 0.8 / 0.9 / 1.0 | sea-going ships and barges | as other rivers |
| middle | 0.5 / 0.65 / 0.8 | barges | as other rivers |
| upper | 0.35 / 0.5 / 0.65 | barges | July and September 0.7, closed in August (low water) |

These are model estimates. No gradient or flow data is loaded, so position on the river stands in for current. Merchants travel by barge, while ships and armies by sea need tidal water.

46 stretches carry a recorded obstruction (heads of navigation with an obstructions note, mostly weirs and mills). From the year the note gives, a barge loses 0.25 / 0.5 / 1 day getting past, and sea-going ships cannot pass. The note and record id travel with the journey.

Every journey result has a `speed_basis` field. It records whether the traveller's speed is a model estimate or was calibrated on 1066 (messenger and forced march, which 1066 therefore cannot test), the river reach rule, and any obstructions passed. No speed is yet taken from period evidence.

### Benchmark journeys

`python -m history_engine.routes --gough ... --rivers ... --bench` runs the permanent journeys in `data/route_benchmarks.json`. Each check compares two journeys, and the numbers are recorded rather than tuned. Run on 2026-12-20:

| Check | Result |
|---|---|
| London–York by any means ≤ by road only | 17.8 d vs 18.0 d, pass |
| Trent upstream > downstream (124 km) | 5.7 d vs 3.5 d, pass |
| Shaftesbury–London: rivers change little | 9.5 d both, pass |
| Nottingham–Boston: river < road | 3.9 d vs no road open in 1066, pass |
| Upper Thames at Radcot, after the 1216 obstruction > before | 0.96 d vs 0.46 d, pass |
| Sea-going ship on the upper Thames | closed, pass |
| Upper Thames in August | closed (model), pass |

London to York gains little from the rivers in this graph, because a merchant's cart and a barge differ by only a few km a day. The catalogue thread's 7-against-9-day figure uses its own speeds.

`travel(a, b, traveller, year, month, size=, closed=)` gives typical days with low and high bounds, the path, and the causes. It accounts for season, army size, and waiting for wind at sea.

`realm(node, year)` gives the polity a place sits in for that year (Cliopatria point-in-polygon), and `landings(polity, year)` gives that realm's coastal places. The engine's `Travel.invasion` picks the landing an army reaches soonest. On this graph, Normandy lands at Pevensey and Norway at Tynemouth; neither was aimed for.

| Route (September 1066) | Seed only | With Gough roads |
|---|---|---|
| London to Tadcaster, forced march | 6.3 days | 6.2 days |
| Pevensey to York, messenger | 4.8 days | 4.7 days |
| London to York, army | 16.6 days | 16.3 days |
| London to Exeter, cart | 15.5 days | 15.5 days |

The forced-march and messenger speeds were calibrated on 1066 itself, so these two routes cannot test the model.

## Settlements and households

`from_domesday(records.jsonl, ...)` builds every Domesday place from the catalogue thread's adapter. This gives 12,047 settlements and 283,137 households, and it loads in about 9 s.

- 10,869 places have recorded households (status verified). Classes are kept as recorded.
- 1,178 places have only the source's dwelling estimate. These are split by national shares and marked inferred.
- Arable comes from ploughlands, or from plough teams where there are no ploughlands, multiplied by acres per ploughland (inferred).
- The holder is the 1066 lord when the year is before 1086. If no 1066 lord is recorded, the 1086 holder is used and labelled as such.
- 1086 annual values (1066 / later / 1086), livestock, and holder lists are kept unchanged in `recorded`.
- The 1086 households stand in for 1066 (inferred).

`step_harvest(year)` runs once a year at Michaelmas:

- Weather is drawn once per region and year from the world seed alone, so all timelines share it.
- Each household eats, loses some stored grain, sells grain for things it must buy, and smallholders earn wages from the lord's store.
- Then come the harvest, seed, tithe, and a rent that is fixed by custom, so it bites in bad years.
- Grain above a cap is sold into goods. The lord's surplus leaves as income.

Every signal has a stable id and lists its causes as fact ids:

- shortage (months of food left)
- surplus
- rent_unpaid (the arrears fall due the next Michaelmas)
- debt_due (with overdue months)
- lord_income
- lord_short

Every number not taken from a source is in `PARAMS` with a low, typical and high value and its basis. The `lean` and `easy` picks put every number at its hard or easy end for households at once.

Share of all Domesday households short of a year's food after the 1066 harvest (seed 1, a normal year):

| Pick | Short |
|---|---|
| lean | 89% |
| typical | 29% (37% after the poor 1067 harvest) |
| easy | 3% |

That band is wide because yields, holding sizes, rents and needs are all inferred. Manorial yields (BAHS, from 1211) and holding sizes are the data that would narrow it. At typical values, the shortages fall on bordars and cottars, and villeins sell a surplus.

### Labour and field capacity

A household sows the smaller of what its people and its oxen can manage, plus help (all model estimates, ranges in `PARAMS`):

- **People.** The village can give a crew (`apply {"kind": "crew", ...}`): each person's capacity from `person_capacity(age, health, skill)` (children help from about seven, full from eighteen, falling after forty-five; skill adds up to a quarter), and the months they are away. Without a crew, the head count times `worker_share`, or a `work_done` report.
- **Seasons.** Workers are counted separately for ploughing and sowing (March, April, October, November) and harvest (August, September); the smaller counts. Someone away on service at harvest is not also reaping at home.
- **Week-work.** A villein household owes `week_work_days` a week on the demesne; those days come off its own workers, so they are not counted twice.
- **Diminishing returns.** Acres = `acres_per_worker` x workers ^ `labour_returns` (0.75 to 0.95): a second or third worker adds less than the first.
- **Oxen.** A household's share of a team of eight ploughs its share of a ploughland; without oxen only spade work (`hand_acres` a worker). Seized or sold oxen cut the sown area; the `labour_short` signal says whether labour or oxen limited it.
- **Help.** At its first harvest, kin, neighbours and hired hands make up `outside_help` (lean 0.5, typical 1.0) of the gap between the holding and the household's own capacity. The help shrinks in proportion when the household loses capacity, so losing a worker or the oxen always costs output. Facts `fact:capacity:` and `fact:help:` carry the numbers.
- **Domesday arable.** Where the lord's and the men's plough teams are recorded, the men's teams set tenant land and the lord's teams the demesne (x `acres_per_ploughland`), instead of ploughlands x a demesne share.

Full Domesday load, normal 1066 harvest, typical: no household is labour-short at the start; 31.7% are short of a year's food (cash needs and small holdings, not labour). Lean: 41% labour-short, every household short of food.

**Who works is read, not sent.** Set `economy.roster = fn(household_id, year)` returning the household's own people (`person, age, health, skill, away_months, cause`). The economy reads it at every harvest, so deaths, summons, migration and return, ageing and households forming or breaking up change the labour without a separate report. A harvest shortfall (`fact:labour:` causes) names the act that took the hands: a death, departure, levy, seized oxen, or a person away with a cause.

**Debts carry their cause.** A loan records the borrower's latest shortage signal and what caused it (a failed harvest, a death that took a worker) in `Obligation.causes`; `debt_due` signals and a `migrate` action's `debts` list carry them on, so injury, then less labour, then debt, then migration is one traceable chain.

Markets reached within a day use the graph's walking speed for the off-graph legs (settlement to its place, place to the market), so there is no second speed in the code.

## Slice acceptance criteria

| Criterion | State |
|---|---|
| Historically grounded settlements and manors | Done: Domesday places, households by class, holders, values |
| Households with population, food needs, land, production | Done; sizes, holdings and yields inferred with ranges |
| Rents, obligations, ownership | Done: render, labour, tithe, arrears, debts, lords from Domesday |
| Road, river and sea routes | Done: curated seed plus Gough roads; rivers and sea are curated only |
| Travel times for people, messengers, armies | Done, with bounds and seasons |
| Seasonal harvests and shortages | Done once a year; no monthly within-year stock yet |
| Household decisions from real shortages | People & Journeys thread (interface delivered) |
| Every event traced to world-state causes | Signals cite fact ids; the chronicle side is People & Journeys |
| Frozen replay baseline preserved | Neither layer touches the Europe baseline |

## Readiness before and after

Run `python -m history_engine.world --evidence build/evidence --compare baseline/readiness-2026-12-20.json`. The changes:

- british_isles 1000–1299: economy thin → partial (Domesday); routes none → thin (145 edges: curated plus the 65 early Gough roads; a source used before its own date is not counted as contemporary); contemporary roots 0 → 1.
- british_isles 1300–1599: routes none → partial (Gough, contemporary); roots 0 → 1.
- europe_west 1000–1299: routes none → thin (19 curated edges). europe_north: 1 edge.
- Nothing got worse.

After the inland navigation load: british_isles 1000–1299 routes thin → partial (879 edges; the rivers are dated 1000–1348, so they count as contemporary), and evidence thin → partial (two independent contemporary roots, Domesday Book and the inland navigation witnesses). For 1300–1599, evidence is also partial (Gough Map plus the inland witnesses to 1348).
