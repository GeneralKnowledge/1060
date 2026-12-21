# Regional Society Test

Spec (review copy): https://claude.ai/artifact/6pQFAJ2LkxUMPb5yufN2c1. Stages R1 to R6 prove that towns,
villages, roads, markets, armies and people can share one world; the first regional test is 1065-1067.

## Stage R1: regional settlement network (this branch)

```bash
python -m history_engine evidence --source dom gough --fetch      # Domesday records, once
python -m history_engine.region                                   # southern cluster, 1065-1067
python -m history_engine.region --config hastings_1065 hastings_1065_north   # both clusters (config only)
python -m history_engine.region --seed 2 --pick lean --json out.json
```

Code: `history_engine/region/` (`load.py`, `state.py`, `run.py`), configs in `region/data/`, tests in
`tests/test_region.py`. No existing module was changed.

What R1 does:

- **Loader with a generic selection rule.** A config names anchor places with a position hint (to tell
  namesakes apart). The loader adds the largest Domesday places within a day on foot of each anchor and
  Domesday places on the foot routes between anchors, and prints why each place is there.
- **One shared economy.** Every settlement is in one `settlements.Economy`; the harvest runs once for the
  region.
- **Full and sampled resolution.** Anchors and villages can be full (every person listed) or sampled
  (a fixed number of full households, the rest counted). `Region.promote` turns a counted household into
  listed people on demand and logs why. Head counts are whole, so promotion never changes mouths.
- **The six-phase week** (world, news, activity, resources, decisions, records) with hooks for later stages.
  Grain may change only in the resources and decisions phases; the run checks this around every phase.
- **Monthly invariant audit**: one place per person, registry matches households, no soldier counted as a
  worker, every ledger record has a cause, aggregate head counts whole. Same seed gives the same digest.

Data handling:

- Domesday is 1086 standing for 1066 (as in `settlements.from_domesday`).
- **Pre-shock correction**: a place worth more in 1066 than in 1086 gets its households scaled by that
  ratio, capped (2.0), inferred, with the values in its basis. It fires on 5 southern places.
- **Missing figures** come from config ranges marked as placeholders: Dover and Hastings (no household
  counts in the dataset), York (the dataset's York row is the rural manor, 16 households), Stamford Bridge
  (no Domesday place of that name). These ranges are not sourced yet. London uses the dataset's own
  dwelling estimate (2,222), which is an inference by the dataset's author.

First run, seed 0, typical pick, in the cloud container: 21 settlements, 6,618 households, 29,744 people, 5,959
simulated individually (budget 3,000-6,000), 82 engine events released, 36 audits, 0 violations, 2.2 s.
With the northern cluster: 32 settlements, 8,246 simulated, 0 violations, 3.3 s.

## Known limits of R1 (handed to later stages)

| Limit | Why it matters | Stage |
| --- | --- | --- |
| The engine still runs its timeline first; phase 1 releases its chronicle week by week | Armies are not yet raised from the live region | R5 |
| News reaches a settlement as a whole, by messenger speed on the route graph, for every chronicle event in Europe | Not yet carried by people, no versions or confidence, no filtering by relevance | R3 |
| Burgesses are farming households (Domesday class mapped to free) | 32% of London, Dover and Hastings households run short of food each year; towns need markets and wages | R2 |
| Chronicle entries without a month are placed in January | Year-resolution dates in the engine | R5 |
| A Gough station near Rye is linked to nothing usable in 1065; settlements are placed only on route-graph places a walker and a messenger can reach | Reported to the routes work | - |
| People are ids only; the village's people (`people/`) are not in any settlement yet | Waits for Living World Integration 1 | R3 |
