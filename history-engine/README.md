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

- 302 polities, 39,061 polity-years, 4,720 anchors.
- Untouched replay: 4,720 of 4,720 anchors fire, none released.
- 600 random single changes: 421 applied, and in all 421 every released anchor
  traces back to the change, nothing before the change differs, and every event
  that still happens is identical to the record. Median 4 anchors released per
  change, largest 345.
- Rulers cover 11,280 of 39,061 polity-years (29%). 2,926 Wikidata reigns had no
  usable dates and 1,127 fell outside the polity's mapped years.
- Only 145 of 428 InvaderGIS links match a Cliopatria polity by name, giving 44
  cause links between polities.

## What is not built

- **Nothing fills a gap.** When a polity is removed, its later history simply
  does not happen. Neighbours do not expand, no successor emerges, a realm whose
  ruler was removed stays without one. The free simulation that takes over a
  released region is the next milestone.
- **Few cause links.** Most polities depend only on their own past, so most
  changes stay local. Wars, battles, marriages and inheritance are not in yet.
- **No geometry.** Borders are kept as an area and a centroid; there is no map.
- Replaying the same record it was built from is a consistency check, not a
  prediction. The scored test is predicting held-out centuries, which needs the
  free simulation first.
