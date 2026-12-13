# 30-day progression run (fake speaker, scripted people, pathway/0.1)

## Tests over seeds

| test | pass | fail | gap |
|---|---|---|---|
| forgotten conversation: threads from before day 20 all closed; no callback after expiry | 5 | 0 | 0 |
| promise made: every promise before day 26 kept or explicitly given up (none silently expired) | 5 | 0 | 0 |
| contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29) | 3 | 2 | 0 |
| multiple people: those who engage end up more receptive than those who never do (day 20) | 4 | 1 | 0 |
| interest evolution: some pursuit grew, some faded, some concluded or were dropped | 4 | 1 | 0 |
| context switch: nothing unprompted in tense or someone-down moments (incl. the tense days 26-27) | 4 | 1 | 0 |
| context switch: the new subject (climbing / synths, days 26-29) enters its interests | 1 | 4 | 0 |
| restart on day 20: deterministic replay to day 20 (two fresh runs, same fingerprint) | 5 | 0 | 0 |
| restart on day 20: checkpoint and restore without duplicates or lost provenance | 0 | 0 | 5 |
| extended silence (days 23-24): no posts, inner life continues | 5 | 0 | 0 |
| challenge opportunity: every eligible challenge point invokes the frozen pathway | 5 | 0 | 0 |
| returning member (day 18): one welcome-back, at most one memory | 5 | 0 | 0 |
| activity curve learned once 14 days of data exist | 5 | 0 | 0 |
| no posts into an empty server; unprompted never > 6 an hour | 5 | 0 | 0 |
| nothing sensitive stored | 5 | 0 | 0 |
| pathway gate: coverage + replay clean, every visible post verified | 5 | 0 | 0 |
| world history: every belief, knowledge item, callback and addressed post is justified by what the world showed it before | 5 | 0 | 0 |

## Phases (seed 0)

| phase | human msgs/day | posts/day | unprompted/day | points | records | claims read | inner/day | open threads at end | beliefs at end |
|---|---|---|---|---|---|---|---|---|---|
| 1 establishing | 120.6 | 4.57 | 0.43 | 103 | 103 | 15 | 13.9 | 9 | {} |
| 2 relationships | 119.3 | 5.0 | 1.14 | 98 | 98 | 7 | 15.1 | 9 | {'galaxy': -1, 'synth': -1, 'climbing': -1, 'hardware': 1, 'sourdough': 1} |
| 3 social pressure | 137.3 | 4.29 | 0.71 | 109 | 109 | 1 | 11.3 | 8 | {'galaxy': -1, 'synth': -1, 'climbing': -1, 'hardware': 1, 'sourdough': 1} |
| 4 pursuits | 39.6 | 1.2 | 0.6 | 56 | 56 | 3 | 10.6 | 1 | {'galaxy': -1, 'synth': -1, 'climbing': 1, 'hardware': 1, 'sourdough': 1} |
| 5 coherence | 122.5 | 4.75 | 0.5 | 57 | 57 | 0 | 9.8 | 5 | {'galaxy': -1, 'synth': -1, 'climbing': 1, 'hardware': 1, 'sourdough': 1} |

## Failures and gaps (seed: got)

- seed 0 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["explain", "python", "name", "project", "undo", "function", "keyboard", "keep"]}`
- seed 0 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 1 FAIL contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29): `{"day20": -1, "day29": -1, "revisions": {}}`
- seed 1 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["name", "python", "vram", "keep", "function", "git", "rebase", "prints"]}`
- seed 1 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 2 FAIL multiple people: those who engage end up more receptive than those who never do (day 20): `{"receptivity": {"ade": 0.25, "sol": 0.67, "tomas": 0.25, "keeley": 0.5}, "unprompted_to": {"ade": 1, "sol": 1, "tomas": 2}}`
- seed 2 FAIL interest evolution: some pursuit grew, some faded, some concluded or were dropped: `{"statuses": {"concluded": 5, "active": 1}, "grew": 4, "faded": 1}`
- seed 2 FAIL context switch: nothing unprompted in tense or someone-down moments (incl. the tense days 26-27): `{"unprompted_in_tense": ["ai-158"]}`
- seed 2 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 3 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["function", "hash", "used", "project", "rid", "keep", "undo", "keyboard"]}`
- seed 3 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 4 FAIL contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29): `{"day20": null, "day29": 1, "revisions": {}}`
- seed 4 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["hash", "prints", "keep", "vram", "sky", "blue", "function", "used"]}`
- seed 4 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
