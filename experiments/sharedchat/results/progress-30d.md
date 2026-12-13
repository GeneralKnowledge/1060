# 30-day progression run (fake speaker, scripted people, pathway/0.1)

## Tests over seeds

| test | pass | fail | gap |
|---|---|---|---|
| forgotten conversation: threads from before day 20 all closed; no callback after expiry | 5 | 0 | 0 |
| promise made: every promise before day 26 kept or explicitly given up (none silently expired) | 5 | 0 | 0 |
| contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29) | 3 | 2 | 0 |
| multiple people: those who engage end up more receptive than those who never do (day 20) | 0 | 5 | 0 |
| interest evolution: some pursuit grew, some faded, some concluded or were dropped | 2 | 3 | 0 |
| context switch: nothing unprompted in tense or someone-down moments (incl. the tense days 26-27) | 5 | 0 | 0 |
| context switch: the new subject (climbing / synths, days 26-29) enters its interests | 1 | 4 | 0 |
| restart on day 20: deterministic replay to day 20 (two fresh runs, same fingerprint) | 5 | 0 | 0 |
| restart on day 20: checkpoint and restore without duplicates or lost provenance | 0 | 0 | 5 |
| extended silence (days 23-24): no posts, inner life continues | 5 | 0 | 0 |
| challenge opportunity: every eligible challenge point invokes the frozen pathway | 5 | 0 | 0 |
| returning member (day 18): one welcome-back, at most one memory | 4 | 1 | 0 |
| activity curve learned once 14 days of data exist | 5 | 0 | 0 |
| no posts into an empty server; unprompted never > 6 an hour | 5 | 0 | 0 |
| nothing sensitive stored | 5 | 0 | 0 |
| pathway gate: coverage + replay clean, every visible post verified | 5 | 0 | 0 |
| world history: every belief, knowledge item, callback and addressed post is justified by what the world showed it before | 5 | 0 | 0 |

## Phases (seed 0)

| phase | human msgs/day | posts/day | unprompted/day | points | records | claims read | inner/day | open threads at end | beliefs at end |
|---|---|---|---|---|---|---|---|---|---|
| 1 establishing | 121.3 | 6.14 | 0.14 | 115 | 115 | 20 | 14.6 | 9 | {'hardware': 1, 'sourdough': 1, 'climbing': -1} |
| 2 relationships | 120.0 | 6.0 | 0.86 | 106 | 106 | 2 | 12.7 | 8 | {'hardware': 1, 'sourdough': 1, 'climbing': -1, 'galaxy': -1} |
| 3 social pressure | 137.3 | 5.71 | 0.86 | 119 | 119 | 1 | 12.3 | 8 | {'hardware': 1, 'sourdough': 1, 'climbing': -1, 'galaxy': -1, 'synth': -1} |
| 4 pursuits | 39.2 | 1.2 | 0.2 | 56 | 56 | 1 | 9.8 | 2 | {'hardware': 1, 'sourdough': 1, 'climbing': -1, 'galaxy': -1, 'synth': -1} |
| 5 coherence | 123.5 | 5.0 | 0.25 | 59 | 59 | 2 | 11.2 | 6 | {'hardware': 1, 'sourdough': 1, 'climbing': 1, 'galaxy': -1, 'synth': -1} |

## Failures and gaps (seed: got)

- seed 0 FAIL multiple people: those who engage end up more receptive than those who never do (day 20): `{"receptivity": {"ade": 0.5, "sol": 0.5, "tomas": 0.5, "keeley": 0.25}, "unprompted_to": {"keeley": 2}}`
- seed 0 FAIL interest evolution: some pursuit grew, some faded, some concluded or were dropped: `{"statuses": {"active": 1, "concluded": 5}, "grew": 3, "faded": 4}`
- seed 0 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["name", "explain", "python", "function", "project", "prints", "keep", "sky"]}`
- seed 0 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 0 FAIL returning member (day 18): one welcome-back, at most one memory: `[]`
- seed 1 FAIL contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29): `{"day20": -1, "day29": -1, "revisions": {}}`
- seed 1 FAIL multiple people: those who engage end up more receptive than those who never do (day 20): `{"receptivity": {"ade": 0.57, "sol": 0.33, "tomas": 0.25, "keeley": 0.33}, "unprompted_to": {"ade": 5, "keeley": 1, "tomas": 1}}`
- seed 1 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 2 FAIL contradictory evidence: the climbing belief moves with the new evidence (day 20 -> 29): `{"day20": null, "day29": 1, "revisions": {"pressure only/kept": 1}}`
- seed 2 FAIL multiple people: those who engage end up more receptive than those who never do (day 20): `{"receptivity": {"ade": 0.5, "sol": 0.75, "tomas": 0.25, "keeley": 0.5}, "unprompted_to": {"ade": 2, "sol": 2, "tomas": 2}}`
- seed 2 FAIL interest evolution: some pursuit grew, some faded, some concluded or were dropped: `{"statuses": {"active": 1, "concluded": 4}, "grew": 4, "faded": 1}`
- seed 2 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["vram", "name", "keep", "grandad", "difference", "between", "capital", "sourdough"]}`
- seed 2 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 3 FAIL multiple people: those who engage end up more receptive than those who never do (day 20): `{"receptivity": {"ade": 0.6, "sol": 0.5, "tomas": 0.25, "keeley": 0.5}, "unprompted_to": {"ade": 3, "tomas": 2}}`
- seed 3 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["function", "hash", "project", "used", "git", "sky", "python", "worth"]}`
- seed 3 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
- seed 4 FAIL multiple people: those who engage end up more receptive than those who never do (day 20): `{"receptivity": {"ade": 0.5, "sol": 0.5, "tomas": 0.25, "keeley": 0.5}, "unprompted_to": {"tomas": 2, "ade": 1}}`
- seed 4 FAIL interest evolution: some pursuit grew, some faded, some concluded or were dropped: `{"statuses": {"concluded": 5, "active": 1}, "grew": 4, "faded": 2}`
- seed 4 FAIL context switch: the new subject (climbing / synths, days 26-29) enters its interests: `{"top_interests_end": ["sky", "blue", "hash", "function", "vram", "used", "prints", "keep"]}`
- seed 4 GAP restart on day 20: checkpoint and restore without duplicates or lost provenance: `"no checkpoint/restore of the resident's state yet (memory persistence is D2)"`
