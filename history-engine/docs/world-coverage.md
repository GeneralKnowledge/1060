# World coverage

How much the knowledge base knows about the whole world, by region and period,
measured on 2026-12-19. This sits beside the Europe 1000-1499 build, which is
unchanged and stays the frozen baseline.

```bash
python -m history_engine.world                      # Cliopatria + Wikidata, worldwide (about 25 minutes the first time, cached after)
python -m history_engine.world --ck3 /path/to/game  # adds the private game comparison
python -m history_engine.world --atlas ../atlas/catalogue --candidates ../atlas/candidates.json.gz
```

Writes `build/world_global.json` (every Cliopatria polity, every year, with
region and dated rulers), `build/world_coverage.json` (the tables below and
more), and `build/kb_world.jsonl` / `build/kb_world_public.jsonl` (knowledge
base; the public file leaves out everything that rests on the game files).
Nothing from the sources is committed.

## Short answer

Nothing outside England was thrown away; it was not loaded. Loaded now:

- **Borders:** all 1,550 Cliopatria polities from 3400 BCE to 2024, 238,807
  polity-years. Europe has 479 of them; West Africa has 5 in 1000-1299, North
  America 3. The border source itself is thin outside Europe and Asia, and has
  almost nothing for societies without states.
- **Rulers:** a dated ruler on Wikidata for **20%** of polity-years by the three
  strict routes, **26%** with two looser routes. 875 of the 1,550 polities have
  no dated ruler at all.
- **Rulers outside the map:** Wikidata dates 126,823 ruler-years to polities in
  years Cliopatria does not map them (Kent's kings after 762, Magadha's after
  501 BCE, Cameroonian sultans before 1960). That points to missing borders, or
  rulers attached to the wrong item, more than to missing people.
- **Game titles (private):** 224 polities linked to Crusader Kings III titles,
  701 game rulers matched to Wikidata people. Where both name a ruler of a
  linked polity, they agree in 7,936 polity-years and name different people
  in 302. Game proposals would fill another 6% of polity-years overall, and lift
  600-1599 coverage from 19% to 45% in Africa and 32% to 45% in Europe. Most
  of those proposals rest on name-only links and are low confidence.

## Ruler routes

| Route | How | Status in the knowledge base |
|---|---|---|
| head of state | polity P35 with dates | verified |
| own office | polity P1906, holders by P39 with dates | verified |
| jurisdiction | offices or noble titles with P1001 = polity (P39, P97) | verified |
| citizen | citizen of the polity (P27) holding a monarch or head-of-state office, with a start date | inferred |
| title | the polity's office (P1906) held as a noble title (P97) | inferred |

The two looser routes matter most in East Asia (5% to 24%): Wikidata files
most Chinese, Korean and Khmer rulers as citizens holding "Emperor of China"
or "king", with no link from the office to the dynasty. They can also pick up
a neighbour's ruler recorded as a citizen, so they stay `inferred`.

## By region group

Polities are counted once each. Percentages are of polity-years.

| Group | Polities | Polity-years | Strict rulers | All routes | With game proposals | Ruler-years outside map | Atlas events | Atlas candidates |
|---|---|---|---|---|---|---|---|---|
| Europe | 479 | 71,344 | 30% | 34% | 44% | 56,275 | 184 | 7,784 |
| West Asia | 297 | 44,102 | 18% | 23% | 27% | 28,323 | 90 | 2,995 |
| Central Asia | 64 | 9,460 | 7% | 14% | 21% | 2,921 | 17 | 214 |
| South Asia | 136 | 26,600 | 10% | 15% | 20% | 5,191 | 17 | 345 |
| East Asia | 157 | 23,330 | 5% | 24% | 29% | 8,292 | 39 | 1,558 |
| Southeast Asia | 124 | 25,389 | 13% | 21% | 27% | 10,240 | 9 | 280 |
| Africa | 169 | 23,128 | 20% | 27% | 36% | 10,942 | 36 | 948 |
| Americas | 112 | 14,828 | 28% | 28% | 28% | 4,502 | 27 | 3,021 |
| Oceania | 12 | 626 | 52% | 61% | 61% | 137 | 1 | 222 |
| **World** | **1,550** | **238,807** | **20%** | **26%** | **32%** | **126,823** | **420** | **17,367** |

Atlas events are the curated World Events Atlas records (PR 66, 420 with a
region); candidates are its unreviewed Wikidata events (status unknown).

## By period

| Period | Polity-years | Strict rulers | All routes | With game proposals |
|---|---|---|---|---|
| 3400 to 1001 BCE | 12,380 | 0% | 10% | 10% |
| 1000 to 501 BCE | 12,835 | 7% | 10% | 10% |
| 500 BCE to 199 CE | 27,694 | 3% | 8% | 8% |
| 200 to 599 | 19,748 | 10% | 20% | 29% |
| 600 to 999 | 33,820 | 14% | 20% | 37% |
| 1000 to 1299 | 40,079 | 20% | 25% | 42% |
| 1300 to 1599 | 39,512 | 25% | 32% | 35% |
| 1600 to 1899 | 36,408 | 26% | 34% | 34% |
| 1900 to 2024 | 16,331 | 67% | 72% | 72% |

## Region by period

Each cell: polities mapped / share of their years with a dated ruler (all
Wikidata routes, no game proposals). A dot means Cliopatria maps nothing there.

| Region | 3400 BCE to 1001 BCE | 1000 BCE to 501 BCE | 500 BCE to 199 | 200 to 599 | 600 to 999 | 1000 to 1299 | 1300 to 1599 | 1600 to 1899 | 1900 to 2024 |
|---|---|---|---|---|---|---|---|---|---|
| british_isles | . | . | . | 21 / 25% | 29 / 22% | 18 / 14% | 6 / 71% | 6 / 90% | 3 / 42% |
| europe_west | . | . | 1 / 0% | 12 / 42% | 45 / 57% | 80 / 38% | 45 / 44% | 29 / 76% | 14 / 86% |
| europe_central | . | . | 1 / 0% | 10 / 7% | 17 / 34% | 28 / 40% | 28 / 34% | 57 / 32% | 17 / 63% |
| mediterranean | . | 3 / 41% | 5 / 23% | 5 / 86% | 15 / 10% | 17 / 16% | 8 / 42% | 18 / 49% | 5 / 93% |
| europe_north | . | . | 1 / 0% | 2 / 0% | 6 / 17% | 13 / 32% | 8 / 24% | 7 / 31% | 11 / 74% |
| europe_east | . | 1 / 0% | 4 / 2% | 6 / 0% | 10 / 8% | 35 / 20% | 37 / 29% | 22 / 31% | 15 / 45% |
| balkans_anatolia | 6 / 0% | 9 / 7% | 32 / 7% | 9 / 21% | 14 / 25% | 35 / 39% | 54 / 35% | 17 / 42% | 35 / 73% |
| middle_east | 9 / 12% | 11 / 21% | 10 / 1% | 6 / 0% | 7 / 61% | 13 / 22% | 6 / 32% | 11 / 17% | 35 / 62% |
| iran | 1 / 0% | 3 / 31% | 5 / 23% | 3 / 74% | 9 / 13% | 8 / 42% | 10 / 20% | 11 / 31% | 15 / 47% |
| central_asia_steppe | . | . | 7 / 2% | 13 / 2% | 14 / 4% | 15 / 20% | 15 / 14% | 14 / 25% | 16 / 63% |
| south_asia | 1 / 0% | 16 / 0% | 30 / 9% | 24 / 8% | 29 / 4% | 30 / 13% | 38 / 33% | 30 / 28% | 11 / 83% |
| china | 2 / 29% | 18 / 2% | 41 / 9% | 32 / 56% | 26 / 56% | 8 / 44% | 10 / 22% | 8 / 56% | 8 / 75% |
| japan_korea | . | . | 9 / 6% | 9 / 26% | 12 / 11% | 5 / 10% | 6 / 60% | 6 / 90% | 6 / 93% |
| southeast_asia | . | . | 4 / 0% | 6 / 9% | 20 / 5% | 27 / 13% | 52 / 24% | 62 / 24% | 32 / 74% |
| africa_north | 9 / 15% | 5 / 4% | 7 / 15% | 3 / 15% | 11 / 22% | 12 / 30% | 8 / 19% | 10 / 19% | 18 / 58% |
| africa_west | . | . | . | . | 1 / 0% | 5 / 0% | 4 / 3% | 14 / 13% | 23 / 81% |
| africa_east | . | 1 / 0% | 2 / 10% | 3 / 35% | 3 / 3% | 4 / 4% | 5 / 44% | 8 / 82% | 13 / 55% |
| africa_central_south | . | . | . | . | . | . | 1 / 80% | 17 / 20% | 27 / 67% |
| americas_north | . | . | . | . | 1 / 0% | 3 / 0% | 3 / 0% | 22 / 13% | 6 / 72% |
| americas_meso | . | 1 / 0% | 4 / 0% | 4 / 0% | 6 / 1% | 4 / 3% | 6 / 13% | 19 / 47% | 23 / 74% |
| americas_andes | . | . | . | . | 1 / 0% | 3 / 0% | 4 / 22% | 12 / 48% | 3 / 91% |
| americas_south | . | . | . | . | . | . | 3 / 0% | 16 / 40% | 14 / 77% |
| oceania | . | . | . | . | . | . | . | 5 / 39% | 8 / 66% |

Regions follow the World Events Atlas vocabulary. Each polity gets the region
where its largest polygon lay for most of its mapped years, so a scattered
empire counts in one place only (the British Empire lands in West Asia, the
Portuguese in South America).

## Readiness: Europe and the eastern Mediterranean, 1000 to 1299

The first world to simulate (decided 2026-12-20). Each dimension is measured
on its own and never merged into one score. Game proposals stay in a column of
their own and are not counted as rulers. Stored per region and period for
the whole world in `world_coverage.json` under `readiness`.

| Region | Polities (border changes) | Rulers strict / inferred | Game proposals (separate) | Successions: parent known / kin | Population loaded | Atlas events / causal links / candidates | Routes loaded | Catalogued, not loaded |
|---|---|---|---|---|---|---|---|---|
| british isles | 18 (75) | 12% / +3% | 16% | 91% / 27% of 22 | 2 polities | 11 / 15 / 176 | none | economy 7, routes 4, environment 3, institutions 2 |
| europe west | 80 (426) | 36% / +3% | 6% | 94% / 40% of 262 | 1 polity | 9 / 11 / 195 | none | economy 4, routes 1, environment 4, institutions 1 |
| europe central | 28 (137) | 40% / +1% | 12% | 58% / 8% of 82 | none | 5 / 7 / 170 | none | economy 3, routes 1, environment 4, institutions 2 |
| mediterranean (Italy) | 17 (80) | 6% / +10% | 35% | 70% / 17% of 23 | none | 3 / 5 / 274 | none | economy 3, routes 1, environment 3, institutions 1 |
| europe north | 13 (57) | 32% / +1% | 18% | 100% / 41% of 59 | 2 polities | 2 / 4 / 90 | none | economy 3, environment 3, institutions 1 |
| europe east | 35 (177) | 20% / +1% | 44% | 86% / 29% of 86 | none | 2 / 5 / 49 | none | economy 3, environment 3, institutions 1 |
| balkans and anatolia | 35 (220) | 28% / +11% | 31% | 95% / 35% of 126 | none | 6 / 11 / 315 | none | economy 3, routes 1, environment 3 |

Levels (none; thin under 25%; partial 25 to 60%; usable 60% and over; events
per 1,000 polity-years: thin under 2, partial 2 to 10, usable 10 and over):

| Region | Polities | Rulers | Succession | Economy | Events | Routes | Evidence |
|---|---|---|---|---|---|---|---|
| british isles | partial | thin | partial | thin | partial | none | thin |
| europe west | partial | partial | partial | thin | thin | none | thin |
| europe central | partial | partial | thin | none | partial | none | thin |
| mediterranean | partial | thin | thin | none | thin | none | thin |
| europe north | partial | partial | partial | thin | thin | none | thin |
| europe east | partial | thin | partial | none | thin | none | thin |
| balkans and anatolia | partial | partial | partial | none | partial | none | thin |

How each is measured:

- **Polities:** Cliopatria polities mapped in the period, with the number of
  dated border segments starting in it. Partial everywhere: borders are
  shapes with dates, with no record of who controlled what inside them.
- **Rulers:** share of polity-years with a dated ruler, strict Wikidata routes
  and the looser (inferred) ones apart.
- **Succession:** over changes of ruler on Wikidata, how often the successor
  has a recorded parent, and how often successor and predecessor are recorded
  as parent, child or siblings. A low kin share can be real (elections,
  usurpations, the Holy Roman Empire) as well as missing data.
- **Economy:** polities with a population estimate the engine has loaded
  (only England, Normandy and Norway). Nothing else economic is loaded.
- **Events:** curated World Events Atlas events and their causal links;
  unreviewed candidates listed apart.
- **Routes:** nothing loaded anywhere.
- **Evidence:** thin everywhere: Cliopatria and Wikidata both draw on
  Wikipedia, so no ruler-year is yet corroborated by an independent root.
- **Catalogued, not loaded:** sources the dataset catalogue has audited for
  this period (Domesday, BAHS yields, Buringh cities, HYDE, Gough Map, Inland
  Navigation, drought atlases, eVolv2k, dioceses atlas and others), counted by
  dimension. The catalogue is frozen; these are what loading would draw on.
  Byzantium and Anatolia have no economic or route source in the catalogue,
  and European plague data starts in 1347.

## Game comparison (private, numbers only)

Crusader Kings III history files (a local copy; game version with the East
Asia expansion, dates 242-1484 after dropping stray early dates) are read the
same way as the England and Wales enrichment, but for every empire, kingdom
and duchy: 1,524 titles, 817 with holders, 9,259 distinct holders.

- **Which title is which polity:** a title stands for a polity in the years
  its holder is a Wikidata ruler of that polity (145 links, at least 5 years
  and a quarter of the title's best match). Only years in which the title
  heads a realm count: a king's own duchies and vassal dukes never stand for
  the kingdom. Where no ruler links them, a title whose English name equals
  the polity's core name is linked by name only (135 links, low confidence).
- **People:** 701 holders match a Wikidata ruler by name and death date, with
  name variants across languages (Heinrich/Henry, Mehmed/Muhammad,
  Basileios/Basil and so on). The independent side here is rulers only, so a
  game ruler who is on Wikidata but never listed as a ruler does not match.
- **Agreement**, polity-years where both have a ruler: agree 7,936; differ
  with both people named 302; differ because the game holder is not among
  Wikidata's rulers 4,900. The independent record has a ruler but the game
  none in 6,556.
- **Families:** for matched holders, fathers agree 371 times and differ 7;
  mothers agree 54 times and differ 0. In 247 and 277 cases the game's
  parent is not among Wikidata's rulers, so it cannot be checked here.
- **Proposals:** 15,389 polity-years the record leaves empty could take a game
  holder: 4,050 through shared-ruler links (550 of them a person Wikidata
  knows) and 11,339 through name-only links. All are stored as `unknown`,
  private, with the link basis in the note.

## What this does not show

- Polities Cliopatria does not map. Stateless, nomadic and chiefdom societies
  are mostly absent, so a high percentage in a thin region (Oceania 61%) is
  of very few polities.
- Whether a dated ruler is right. Wikidata's dates are taken as given; the
  looser routes can attach the wrong person.
- Officials, nobles and families below the ruler outside England and Wales.
  The worldwide person set is the rulers themselves plus their parents.

## Next, by expected gain

1. **China Biographical Database** (about 530,000 people with offices and
   kinship): officials and families for China, the largest gap after rulers.
2. **Rulers outside the map:** 126,823 ruler-years point at polities or spans
   Cliopatria lacks. Review by region and add them as polities with no
   geometry (status inferred).
3. **Seshat Equinox 2020 / continuous polities** (CC BY 4.0) for population,
   government and military variables per polity, which the simulation needs to
   run outside England.
4. Widen the person set beyond rulers (Wikidata nobles and consorts by
   region) so more game holders and parents can be checked.
