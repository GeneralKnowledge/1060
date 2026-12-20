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

The pack has four troop types: household infantry, levy spearmen, archers
and mounted knights. Since stage 2 (below) their figures are derived from
their equipment. How much each thing matters, from 200 to 400 battles per
cell between otherwise equal armies:

| Change to the attacker | Attacker wins |
|---|---|
| Nothing (even fight) | 52% |
| 10% more men | 66% |
| 20% more men | 79% |
| 50% more men | 95% |
| Twice the men | 100% |
| Commander skill 0.2 instead of 0.5 | 25% |
| Commander skill 0.8 instead of 0.5 | 77% |
| Supply 0.85 instead of 1 | 23% |

Commander profiles for seven people are in
`chains/england_1066_commanders.json`: the facts in each note are documented,
the numbers are the curator's judgement and labelled inferred. Anyone else
gets a middling generated profile.

The real 1066, 200 seeds, king of England in 1067, as the battle model has
changed (no value was adjusted after seeing any of these):

| Model | Harold | William | Hardrada | Someone else |
|---|---|---|---|---|
| Version 1, one roll on totals | 90 | 98 | 5 | 7 |
| Version 2, hand-set unit ratings | 41 | 155 | 0 | 4 |
| Version 2, ratings derived from equipment (stage 2) | 51 | 149 | 0 | 0 |
| The same on the route graph with geography | 51 | 149 | 0 | 0 |
| Armies raised from settlements (stage 3), stand-in rows | 182 | 18 | 0 | 0 |
| The same on the route graph with geography | 160 | 40 | 0 | 0 |

No run has a coherence problem or an untraceable event, an untouched world
still generates nothing, and the frozen baseline is identical.

What the table shows is that the answer depends on how the armies are made
up far more than on the dice. With hand-set shares William wins 193 of 200
battles against Harold; with armies raised from settlements Harold holds in
182 of 200 runs. Neither is tuned and neither should be believed yet: 1066 is
a validation case, and the model does not pass it in either direction.
Hardrada arrives with 800 to 1,500 men and always loses.

## Geography separate from tactical terrain (stage 1)

`geography.py` describes the land and knows nothing about fighting. A place
has a mix of biomes (farmland, downland, heath, woodland, upland, marsh), a
mix of relief (flat, rolling, steep), and may have a river and a coast. From
those it lists the kinds of ground around the place with the share each takes
up. The military pack then says which tactical terrain each kind of ground
makes (each terrain's `where`), so another period can read the same land
differently. A check confirms every kind of land makes exactly one terrain.

`data/geography_seed.json` describes 51 places in England and Normandy.
Relief follows the modern landscape. Land cover is the curator's estimate of
the 11th-century landscape, labelled inferred, with shares good to about 0.2
either way. Domesday woodland and meadow can replace it place by place.

When the simulation has a route graph, a battle is fought where the attacker
arrives (its landing place), and the defender picks from the ground that
exists there; a better commander scouts more of it. The battle event records
the place, biome, relief, the terrain it made and the evidence status. With
no route graph nobody knows where the armies meet, so the pack's old regional
weights are used and the event says `regional_weights`.

The same 4,000 against 4,000, attacker's wins by the land they meet on:

| | Level farmland | Steep downland | Rolling woodland | Level marsh |
|---|---|---|---|---|
| Norman army attacks Norse | 85% | 52% | 34% | 46% |
| Norman army attacks English | 99% | 92% | 79% | 84% |

Most of the rest in woodland and marsh is indecisive (45% and 50% against the
Norse), not a defender's win.

Downstream, in a test world: the same invasion by a cavalry-heavy army
conquers the realm far less often when its landing place is marsh than when
it is farmland, and the cause is on the battle event.

1066 on the route graph with geography, 200 seeds: William lands at Pevensey,
Harold chooses the marsh in 170 of 200 battles and woodland in 29, and still
loses 193. So the land now shapes the battle; army size and make-up still
decide it.

A journey over a route whose evidence is later than the journey (a road first
drawn about 1360, used in 1066) is marked `later_evidence` with the gap in
years, on travel results and on news.

## Equipment and weapon properties (stage 2)

The pack no longer states an attack, a toughness or a counter table for any
troop type. It describes equipment by properties on a 0 to 1 scale, and each
troop type by what it carries and how well it is trained:

- weapons (spear, sword or axe, lance, bow): reach, lethality, shock, missile
- shield: cover; armour (none, padded, mail): protection, weight
- mount (warhorse): shock, speed, bulk, exposure to missiles
- troop type: weapon, shield, armour, mount, training, cohesion

`military.derive_units` turns those into working figures, and
`military.matchup` gives how hard one type hits another:

- Missiles are blunted by shields and armour, and hurt horses.
- A mounted charge is blunted by the reach of the weapons facing it for as
  long as the men holding them keep their order. Order falls with morale, so
  a shaken spear line stops a charge less well (0.98 steady, 1.19 shaken).
- A charge also frightens: it costs the receiving side morale each round,
  less against long weapons and steady men, and nothing where the ground
  stops a charge.
- Longer weapons help in close fighting, and against horsemen; a shield
  helps a little; mail makes men harder to kill; heavy kit suffers in marsh.

The coefficients are in the pack (`rules.derive`, `rules.interactions`), set
once on physical reasoning and not adjusted against any battle.

Swapping 30% of a levy army for one troop type, open ground (row attacks
column):

| | all levy | + household infantry | + archers | + knights |
|---|---|---|---|---|
| + household infantry | 90% | 48% | 68% | 83% |
| + archers | 83% | 28% | 52% | 46% |
| + knights | 64% | 18% | 52% | 51% |

Armoured infantry that keeps its order stops knights, knights break a plain
levy, archers hurt men without mail and do little to men with it. Archers
against household infantry reverse in marsh (86%), and knights against levy
drop from 64% to 7% there.

Changing one piece of equipment, Norman army against English, 4,000 each on
a ridge: as described 89%; English levy without shields 99%; English levy in
mail 73%; English levy with swords instead of spears 82%. Downstream, in a
test world, putting the defender's levy in mail cuts how often the same
invasion conquers the realm from 15 runs in 60 to 5.

## Armies raised from settlements (stage 3)

`recruitment.py` builds an army from the men its settlements owe and can
equip. It reads settlement rows (households by class, annual value, goods;
the shape `Economy.settlements_in` returns on the routes and economy branch)
and the realm's institutions from the pack:

- A levy on **value** raises one man per so many pence of annual value, and
  that value pays for his kit. A levy on **households** raises one man per so
  many households of named classes, armed from the household's own goods. A
  settlement too poor for a spear and shield sends no one.
- Each levy says whether its men will go abroad or only defend. A
  defence-only levy turns out only from settlements within 60 km of the
  host's march from the realm's centre to the fighting (`levy_gathers`
  "march", the default) or of the fighting alone ("fight", the first version).
  The march is a straight line for now, and gathering takes no time yet.
  Changed after the Domesday run showed a median of 14 levy men in the field;
  on stand-in rows it moves 1066 further from the recorded result (Harold king
  in 1067 in 185 of 200 runs, from 160), so it was not chosen to fit it.
- Kit cost is in the pack. Training is not kit: landed part-time soldiers in
  mail are a separate troop type from household professionals.

The English rules are household troops, five-hide service (Domesday's
Berkshire custom of one soldier per five hides, converted at a pound of value
a hide) and a general levy. The Norman rules are knight service, household
foot, and foot and archers. The Norse rules are the hird and the ship levy.
Every rate has a low, typical and high value and a note on its basis; all
are inferred.

A realm with no settlement records gets one stand-in row built from its
population estimate, using England's 1086 class shares and value per
household. That is an assumption carried to other realms and years, and
every contingent from it is flagged. On this branch every realm is a
stand-in: the Domesday settlement records live on the routes and economy
branch, and the same code reads them there.

Each battle event records how both armies were raised (by levy and troop
type, how many were too poor to arm) and the losses by settlement, ready to
be written back to the settlements.

1066 with stand-in rows, median armies: William 9,400 (historians give 7,000
to 12,000), Harold 12,400 (5,000 to 13,000, so at the top), Hardrada 1,500
(7,500 to 15,000). Harold's army is two thirds armoured part-time soldiers,
because five-hide service is by far his largest obligation; William's is a
quarter knights. Harold is king in 1067 in 182 of 200 runs.

Local effect, in a test world: the levy comes only from the village near the
landing place, and that village takes more of the losses. Downstream: ruin
that village (a quarter of its households, no goods to arm with) and the
defending army shrinks from about 400 to 185, and the invader's wins go from
12 in 59 to 54 in 59.

Not in yet: wealth and treasury, ships, allies, sieges, weather, losses
reducing population, the winner's commander dying, Wales as an actor, vassals
as individuals bringing their own troops, a conquered realm changing its army,
marriages and births invented by the simulation, and any change to a realm's
shape beyond its area.

See `docs/world-schema.md` for the shared schema and event contract.

## The calendar of a campaign: logistics and seasons (stage 5)

`history_engine/campaign.py` works out the calendar of one invasion when a
route graph is present. The pack's `rules.campaign` holds every number; the
core names no month or season.

- The invader sets out in one of the pack's campaigning months. The crossing
  takes what the route graph says for an army in that month.
- News of the landing goes to where the defending host is (the realm's centre,
  or the place of its last battle that year) at messenger speed.
- The defender gathers for between 3 and 21 days, fewer the bolder his
  commander. In that time a summons goes out and men walk in, which sets how
  far from the march a local levy can come from. This replaces the fixed 60 km.
- The defender marches to the landing at army speed.
- Both hosts carry 30 days of food. Each day past that costs strength, less in
  months when the country can feed a host (`forage`, by month). The invader
  has been out since he sailed, so he is usually the hungrier.
- Field work (`field_work`, by month) keeps back part of any levy counted on
  working households. Men kept on land value are not held back.

The battle event carries the whole calendar (`changes[0].calendar`, status
generated) and cohorts carry the month they were raised. `--calendar off`
restores supply by distance. Without a route graph there is no calendar and
earlier results are unchanged.

All values are design values set once and labelled inferred. Tests cover the
local effects and three downstream ones on a toy realm: a cautious defender
fields about twice the levy and loses the realm 22 times in 60 instead of 38;
a road ten times longer cuts the invader's supply to 0.76 and conquests from
174 to 158 in 300; an invasion in the busiest farming month meets a thinner
levy.

**1066 as a validation case** (200 seeds, route graph and geography from the
routes branch, stand-in settlements, nothing adjusted): William crosses in 6
days, news takes 7, Harold gathers for 7 and marches 29, so William has been
49 days in the field (supply 0.96) and Harald of Norway 66 (0.86). Harold is
king in 1067 in 199 runs, Edgar in 1, William in 0. The model fails this case
more plainly than before, and the reasons are visible: the English host
arrives whole and unhurried at each landing (26,000 men against 9,600), the
two invasions never overlap in time, a levy can be kept out without limit,
and the defender never chooses to come quickly with only part of his host.

**One calendar for the year.** Invasions of one realm in one year are now
ordered by the day they land. A host already in the field does not gather
again, can only turn to a new landing once it is free and has heard of it,
and its days in the field keep counting, while the later invader waits
ashore. On the same stand-in 1066 case this gives Harold 195, William 4,
Edgar 1: the English host reaches the second fight after about 51 days out
(supply 0.92) but still 25,000 strong.

**On real Domesday rows** (routes branch, 12,047 places, 200 seeds, before the
shared calendar): levies beside the battle only, William 107 / Harold 93;
levies along the march, Harold 113 / William 87; with the calendar, Harold
158 / William 42, Harold's host 11,662 against William's 9,145.

**Terms of service.** A levy may carry `term_days` in the pack, with a note
saying why (two months for the English landed service, from the Berkshire
custom; forty days for Norman knight service, attested later and labelled
inferred). Once a host has been out longer than a levy's term, 5% of that
levy's men leave for each further day. Kept men have no term. Men who go home
are not casualties and nothing is written back. On a toy realm a 20-day term
turns a cautious defender's wide levy from an advantage into a loss.

**Foraging.** An invader out longer than his food lasts takes grain from the
named settlements within 30 km of his landing, through the settlement layer
(`apply` with kind `forage`), in proportion to what each holds. What they do
not hold he goes without, and his supply is worked out again from what was
found. The battle's calendar records what was asked, taken and from where. On
a toy realm, bare country round the landing saves the realm more often.

With both, the stand-in 1066 case is Harold 155, William 45 (first run with
the terms as set; nothing changed afterwards). The swing from 195 comes from
English levies past their two months by the second fight (the host falls from
about 25,000 to 20,500 to 22,500), not from any change to combat values.

**On real Domesday rows** with terms and foraging (routes branch, 200 seeds):
Harold 119, William 76, Harald 5. Harold fields 12,258 of 36,946 owing;
William 8,505. Levies went home before 156 of 458 battles on the defending
side. William took all he asked for (about 29 tonnes) from 96 places.

**March at once or wait.** With a calendar, men who owe service from their
land must be summoned and walk in like the local levy, so the days a
commander spends gathering decide how much of the realm's owed service he
has. A levy marked `kept` in the pack (household men) comes whatever the
haste. This replaces the fixed discount for a large realm. Stand-in 1066 after
this change: Harold 170, William 29, Edgar 1 (the stand-in rule counts area
along the march, which gives England a larger host than before). On real
Domesday rows: Harold 145, William 55; Harold's host 14,331 (household troops
1,929 kept, five-hide service 2,602 from the corridor, general levy 4,360),
William's 8,462. The corridor runs through dense country, so it yields more
than the old realm-size discount did.

Not built: re-gathering a host for a second landing, pay to keep
men past their term, weather on individual days, sieges, ships.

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
