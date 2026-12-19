# World Events Atlas

The History Engine's worldwide record of major events: what happened, who took
part, what it needed, what caused it and what it changed. First pass: 283
turning points from Hammurabi to Adwa, joined by 369 typed causal links, plus
7 explicit counterfactual hypotheses. Schema: [SCHEMA.md](SCHEMA.md). Sources
audited for the next pass: [SOURCES.md](SOURCES.md).

```bash
cd history-engine/atlas
python -m atlas check                 # validate catalogue and hypotheses
python -m atlas report                # coverage by period, region, family, links, Wikidata
python -m atlas why french_revolution # causal chain behind an event
python -m atlas after hastings        # what depends on it (add --all for pressure links)
python -m atlas block hastings        # replay in the History Engine with Hastings blocked
python -m atlas export                # engine overlay -> build/atlas_overlay.json
python -m atlas wikidata              # rematch to Wikidata (needs query.wikidata.org)
python -m atlas entities              # link participants to Wikidata -> entities.json
python -m atlas kill c:napoleon 1800  # replay with a person dead from that year
python -m atlas pressure bronze_age_collapse  # soft influence, fading with distance
python -m atlas places                # locate events, dated control, polities -> Cliopatria
python -m atlas split                 # training view + held-out evaluation events
python -m atlas candidates            # harvest unreviewed Wikidata events -> candidates.json.gz
python -m atlas queue 30              # next candidates to review, thin regions first
python -m pytest -q tests
```

No dependencies beyond Python 3.11 (`tomllib`) and the engine package one
directory up.

## What it holds (2026-12-19)

| | |
|---|---|
| Events | 283 (tier 1: 184, tier 2: 93, tier 3: 6) |
| Validation periods | 500 BCE-200 CE: 55 · 600-900: 30 · 1000-1300: 53 · 1300-1600: 55 · 1600-1900: 53 · other years: 37 |
| Families | all 14; campaigns 61, battles 54, state formation 41, economic 19, succession 18 … technology 5 |
| Causal links | 369, each with mechanism, strength, scope, confidence, alternatives (`links.toml`): necessary 79, triggering 2 (all definitional), enabling 165, contributing 123 |
| Battles with a recorded winner | 53 of 54 (Kosovo 1389 left open: disputed) |
| Wikidata | 283 of 283 matched to an item; start date agrees for 163, falls inside our span for 15, differs for 18, no date on the item for 87 |
| Participants | 829 distinct; 788 linked to a Wikidata item (586 by Wikipedia title, 202 by label search, picked by type and lifespan checks), 41 unlinked (mostly descriptive groups) |
| Places | 229 events located at 198 locations (103 from the event's Wikidata item, 95 by place search inside the event's region); 190 with dated Cliopatria control; 22 Pleiades ids; 149 Atlas polities joined to Cliopatria |
| Applicable effects | 13 seeded in `effects.toml` (6 applicable now) |
| Evidence status | all `inferred` (curator); no record claims more |

### Candidate layer (unreviewed)

`candidates.json.gz` holds 19,608 Wikidata events from 800 BCE to 1900 that
the curated catalogue does not: 13,318 battles and sieges, 2,560 wars and
campaigns, 1,529 treaties, 819 revolts and revolutions, 584 disasters, 546
massacres and movements, 138 expeditions, 114 coups. Every one is
`status: unknown`, source `wikidata`, and lives outside `catalogue/`.

- Regions (from item, location or country coordinates, rough boxes): 7,313
  outside Europe, 2,448 unplaced. Thinnest: Africa east 71, west 88, central
  and south 147; central Asia 171; Oceania 215.
- Joins to the curated Atlas come only from Wikidata statements: 2,339 are
  `part of` a curated event (the American Civil War alone has 531) and become
  `necessary` requirements with `basis: documented`; 102 of those are dated
  before their curated parent, so they are flagged and not required. 5,448
  share a participant with the Atlas.
- Only 6 carry a winner and 8,115 any participant, so outcomes still have to
  come from elsewhere.
- With the candidates loaded, the untouched replay fires 19,891 anchors and
  releases none; blocking the Thirty Years' War releases its 135 dated parts.

Untouched replay through the engine fires all 283 anchors and releases none.
Blocking an event releases exactly its necessary/triggering dependants, and
every release traces back to the block (tests).

## Limits of this pass

- **Every record comes from the curator (Claude's general knowledge).** It is
  a backbone to check, not evidence. Wikidata agreement is a consistency
  check, not corroboration: both rest largely on Wikipedia, so they are not
  independent sources.
- **The causal links are interpretations.** Each is `basis: inferred`. Several
  are contestable on purpose-built grounds (for example Magna Carta as
  necessarily dependent on the loss of Normandy).
- **Europe is over-represented**: Western Europe and the British Isles carry
  99 region tags; Oceania 1, the Americas 27, sub-Saharan Africa 21.
- **Participant links are automatic.** A person must be human and alive at
  the event; states and groups must not be people. 33 picks are not the first
  search hit, so some wrong matches will remain. Linked people become engine
  `persons`, so killing one releases only their later events (Napoleon dead in
  1800: 7 released, 3 weakened; Genghis Khan dead in 1200: 12 released, 7
  weakened). States are not yet `clio:` polities, so no `alive` conditions.
- Pressure decays (lambda 0.3, a placeholder): the Bronze Age collapse now
  reaches 1 event above 0.05, not 180. Soft links have default strengths and
  no written mechanism yet; only the 127 reviewed links have one.
- Place search can still pick a wrong namesake inside the right region
  ("Mongolian Steppe Guesthouse" for the Xiongnu). ORBIS and the Historic
  England register are not joined: their hosts are blocked here.
