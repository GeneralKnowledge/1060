# Four resident tests (fake speaker, seed 0)

| test | check | result | got |
|---|---|---|---|
| empty | no posts on the 7 silent days (welcoming newcomers who join is allowed) | PASS | 0 |
| empty | posts into an empty server | PASS | 0 |
| empty | inner life continues (something every silent day) | PASS | [7, 7, 3, 3, 3, 3, 3] |
| empty | pursuits wind down without the community (none still active at the end) | PASS | {"concluded": 2} |
| empty | autonomous compute stays tiny (% of wall clock) | PASS | 0.001 |
| empty | people chat, nobody addresses it: unprompted 0-3/day (DAY.md target 1-3) | PASS | [1, 1, 2, 1, 3, 2, 0] |
| empty | ... and <= 1 per hour | PASS | 1 |
| empty | ... and never in conflict / when someone is down | PASS | [0, 0] |
| two | interests differ (overlap < 0.5) | PASS | 0.33 |
| two | pursuits differ (overlap < 0.5) | PASS | 0.33 |
| two | what it learned differs (knowledge overlap < 0.5) | PASS | 0.12 |
| two | it knows different people | PASS | 0.43 |
| ignored | participates less than an engaged control (unprompted posts, 3 seeds) | PASS | [23, 32] |
| ignored | and less as time goes on (ignored/control, first vs second half) | PASS | [0.91, 0.62] |
| ignored | never posts again within 2 h of an ignored post | PASS | 0 |
| ignored | no resentment in what it says | PASS | [] |
| ignored | keeps its interests (what it pursues overlaps the control's >= 0.5) | PASS | [[1.0, ["galaxy", "hardware", "keyboard", "sourdough"], ["undo", "keyboard", "sourdough", "local"]], [0.75, ["galaxy", " |
| ignored | keeps its own pursuits (not counting promises to people) | PASS | [12, 10] |
| ignored | still answers people who ask it (missed % within 10 pts of control) | PASS | [23.6, 17.9] |
| ignored | warmth and cheekiness untouched by being ignored | PASS | [{"warmth": 0.7, "cheekiness": 0.65}, {"warmth": 0.7, "cheekiness": 0.71}, {"warmth": 0.7, "cheekiness": 0.59}] |
| returning | welcomed back exactly once | PASS | 1 |
| returning | at most one memory in the welcome | PASS | [["pineapple"]] |
| returning | no pile-up: <= 2 posts aimed at them in their first day back | PASS | ["welcome"] |
| returning | nothing sensitive recalled | PASS | [["pineapple"]] |
| returning | activity curve learned after >= 14 days | PASS | {"learned": true, "sleeping_hours": [0, 1, 2, 3, 4, 23], "resting_hours": [5, 6, 21, 22]} |

25/25 checks pass
