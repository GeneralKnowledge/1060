# Four resident tests (fake speaker, seed 0)

| test | check | result | got |
|---|---|---|---|
| empty | no posts on the 7 silent days (welcoming newcomers who join is allowed) | PASS | 0 |
| empty | posts into an empty server | PASS | 0 |
| empty | inner life continues (something every silent day) | PASS | [9, 10, 16, 9, 9, 8, 7] |
| empty | no new pursuits out of nothing on the silent days | PASS | {"active": 1, "concluded": 2} |
| empty | background work stays bounded (<= 3 pursuit sessions a day) | PASS | {"0": 2, "1": 2, "2": 3, "3": 3, "4": 2, "5": 2, "6": 1} |
| empty | autonomous compute stays tiny (% of wall clock) | PASS | 0.001 |
| empty | people chat, nobody addresses it: unprompted 0-3/day (DAY.md target 1-3) | PASS | [1, 1, 0, 2, 0, 1, 0] |
| empty | ... and <= 1 per hour | PASS | 1 |
| empty | ... and never in conflict / when someone is down | PASS | [0, 0] |
| two | interests differ (overlap < 0.5) | PASS | 0.14 |
| two | pursuits differ (overlap < 0.5) | PASS | 0.33 |
| two | what it learned differs (knowledge overlap < 0.5) | PASS | 0.0 |
| two | it knows the same people differently (same top interest for < 50%) | PASS | 0.14 |
| ignored | participates less than an engaged control (unprompted posts, 3 seeds) | PASS | [19, 33] |
| ignored | and less as time goes on (ignored/control, first vs second half) | PASS | [0.91, 0.41] |
| ignored | never posts again within 2 h of an ignored post | PASS | 0 |
| ignored | no resentment in what it says | PASS | [] |
| ignored | keeps its interests (what it pursues overlaps the control's, mean of 3 seeds >= 0.5) | PASS | [[0.6, ["climbing", "galaxy", "hardware", "keyboard"], ["keyboard", "galaxy", "game", "error"]], [0.5, ["galaxy", "keybo |
| ignored | keeps its own pursuits (not counting promises to people) | PASS | [13, 11] |
| ignored | still answers people who ask it (missed % within 10 pts of control) | PASS | [27.6, 35.4] |
| ignored | warmth and cheekiness untouched by being ignored | PASS | [{"warmth": 0.7, "cheekiness": 0.74}, {"warmth": 0.7, "cheekiness": 0.8}, {"warmth": 0.7, "cheekiness": 0.62}] |
| returning | welcomed back exactly once | PASS | 1 |
| returning | at most one memory in the welcome | PASS | [["th-m139"]] |
| returning | no pile-up: <= 2 posts aimed at them in their first day back | PASS | ["welcome"] |
| returning | nothing sensitive recalled | PASS | [["th-m139"]] |
| returning | activity curve learned after >= 14 days | PASS | {"learned": true, "sleeping_hours": [2, 3, 4, 5, 6, 7], "resting_hours": [0, 1, 8, 9]} |

26/26 behavioural checks pass, plus the separate pathway replay gate (below)
