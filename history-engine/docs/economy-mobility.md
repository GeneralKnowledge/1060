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

Evidence stays thin until a second independent contemporary root is loaded for the same region and period.
