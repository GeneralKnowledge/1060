# Event and place sources for the Atlas: audit (2026-12-19)

Desk audit of the sources named for the Atlas, plus Wikidata's event
coverage. Licences are recorded, not acted on (personal use). Nothing here is
downloaded or committed. "Reach" is whether this cloud environment can fetch
it today.

| Source | What it gives the Atlas | Size / coverage | Licence | Access | Reach | Priority |
|---|---|---|---|---|---|---|
| Wikidata | Event items, dates, coordinates, participants (P710) | Battles (P31 Q178561 with P585): 549 in 500 BCE-200 CE, 394 in 600-900, 946 in 1000-1300, 1,613 in 1300-1600, 5,092 in 1600-1900. About 40% have two or more participants, about 50% coordinates. **Winner (P1346): 3 battles in total.** | CC0 | SPARQL | Yes (POST) | Now: identities, dates, places. Outcomes must come from elsewhere |
| [Pleiades](https://zenodo.org/records/14828116) | Ancient places with ids, names, coordinates, time periods | 41,200 place resources (v4.0.1, Feb 2025) | CC BY 3.0 | Zip on Zenodo (253 MB); GitHub | Yes (Zenodo; raw.githubusercontent.com isawnyu/pleiades.datasets data/gis CSVs used) | Used: 22 Atlas locations carry a Pleiades id (name match within 10 km, events before 700 CE). Ids only committed |
| Pelagios / [Linked Places format](https://blog.whgazetteer.org/2018/09/11/lp-format/) | Not a dataset: the format and network linking gazetteers (Pleiades, WHG, TM). Names, geometries and relations each with a `when` | Format spec | Open spec | JSON-LD | Site blocked | Adopt the Linked Places `when` model for place attestations |
| [Trismegistos](https://trismegistos.org/dataservices) | Ancient people, places, texts; place matcher to 20 partner projects | Counts not published on the services page | CC BY-SA 4.0 | Place dump (CSV/JSON), person JSON/RDF, GeoJSON | Site blocked | Later: identities for ancient Egypt and the eastern Mediterranean |
| [ORBIS v2](https://purl.stanford.edu/mn425tz9757) | Roman transport network: sites, edges with distance, days and cost in denarii, by road, river and sea | Node and edge tables (2014) | CC BY 3.0 | Stanford Digital Repository | Not tested | Next for the simulation: travel time and cost for Roman-era campaigns and trade |
| [Getty TGN](https://data.getty.edu/vocabularies/docs/) | Place names, historical and current, with hierarchy | Millions of records across AAT/TGN/ULAN | CC0 (new service, Dec 2026) | Linked Art JSON-LD and CSV downloads, "in progress" | Site blocked | Later: name variants for medieval and early-modern places |
| Battlefields Trust ([Battlefields Hub](https://www.battlefieldstrust.com/resource-centre/faq/)) | Researched accounts, maps and sources for British battles, Maldon (991) to Sedgemoor (1685) | "Hundreds" of sites; no field list | No reuse terms published; no download | Web pages | Site blocked | Reference only; read by hand for England/Wales battles |
| Historic England [Register of Historic Battlefields](https://www.planning.data.gov.uk/dataset/battlefield) | Official battlefield boundaries in England | 94 records | OGL v3.0 | CSV, JSON, GeoJSON, Parquet | Not tested | Next for England/Wales: battlefield polygons |
| Regesta Imperii ([RI online](https://www.deutsche-digitale-bibliothek.de/item/OW4YSOE6TVYO7EJ5CSZZ5SBRAKWCVIGU?lang=en)) | Dated, placed acts of emperors and kings: an itinerary of rulers, documents and witnesses | Count and period not stated on the pages opened (not confirmed: about 190,000 regesta, Carolingians to Maximilian I) | "Freely available for subsequent use"; no named licence found | CEI (TEI-XML) per regest | Site blocked | Next for the Holy Roman Empire: ruler whereabouts and dated political acts |

## What this means

- **Outcomes are the gap, worldwide.** Wikidata records a winner for 3 of
  about 11,600 dated battles. None of the audited sources supplies outcomes
  as data. The Atlas's curated `winner` and `outcome` fields (53 of 54 battles)
  are the only structured outcomes we have, so they need sourcing: per-event
  citations, starting with tier-1 events.
- **Places are well served.** Pleiades (ancient), TGN (all periods), Wikidata
  coordinates and Historic England polygons cover where; the Linked Places
  format is the model to copy for dated place attestations.
- **Causal links exist in no dataset.** They will stay curated, each with a
  cited argument once sourced (`basis: documented`).

## Hosts the next pass needs

atlantides.org (Pleiades site), www.trismegistos.org, orbis.stanford.edu,
purl.stanford.edu / stacks.stanford.edu, data.getty.edu, www.planning.data.gov.uk,
www.regesta-imperii.de and api.regesta-imperii.de are not reachable from the
cloud environment today. Zenodo (Pleiades dumps) and query.wikidata.org are.

## Used in places.json

- Cliopatria v0.2.2 (Seshat, CC BY 4.0): dated control spans derived by point-in-shape for
  Atlas locations and candidates (`held_by`). Derived values committed with attribution; the
  shapes stay in data_cache/.
- Pleiades (CC BY 3.0): place ids and names for ancient locations.
- Wikidata (CC0): event and place coordinates.
