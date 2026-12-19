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

Results over 200 seeds each:

| | Edward dies in 1060 | Real 1066 with Harold's accession not pinned |
|---|---|---|
| First chosen king is Harold | 178 | 180 |
| King in 1067: Harold | 106 | 114 |
| King in 1067: Harald Hardrada | 80 | 76 |
| King in 1067: William | 13 | 9 |
| Coherence problems (dead ruler, empty throne, no territory) | 0 | 0 |
| Events or releases not traceable to the change | 0 | 0 |
| Generated events per run | 39 | 39 |

With the simulation attached and nothing changed, it generates nothing and the
record replays exactly.

How to read this. The choice of Harold matches the record. The war model does
not: the recorded outcome, William king by 1067, comes up in under 5% of runs,
and Norway wins far too often, because strength is the square root of a
realm's mapped area and Norway's area is large. The rules are version 0 and
were not tuned. Military strength needs people and money, not area.

Not in yet: Wales as an actor (Welsh realms only take land in raids), vassals
choosing sides, marriages and births invented by the simulation, peace
settlements, and any change to a realm's shape beyond its area.

See `docs/world-schema.md` for the shared schema and event contract.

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
