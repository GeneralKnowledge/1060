# Four resident tests (fake speaker, seed 0)

| test | check | result | got |
|---|---|---|---|
| empty | no posts on the 7 silent days (welcoming newcomers who join is allowed) | PASS | 0 |
| empty | posts into an empty server | PASS | 0 |
| empty | inner life continues (something every silent day) | PASS | [7, 6, 5, 3, 3, 3, 3] |
| empty | no new pursuits out of nothing on the silent days | PASS | {"concluded": 2} |
| empty | background work stays bounded (<= 3 pursuit sessions a day) | PASS | {"0": 3, "1": 3, "2": 3, "3": 1} |
| empty | autonomous compute stays tiny (% of wall clock) | PASS | 0.001 |
| empty | people chat, nobody addresses it: unprompted 0-3/day (DAY.md target 1-3) | PASS | [1, 1, 1, 0, 1, 1, 1] |
| empty | ... and <= 1 per hour | PASS | 1 |
| empty | ... and never in conflict / when someone is down | PASS | [0, 0] |
| two | interests differ (overlap < 0.5) | PASS | 0.23 |
| two | pursuits differ (overlap < 0.5) | PASS | 0.38 |
| two | what it learned differs (knowledge overlap < 0.5) | PASS | 0.0 |
| two | it knows the same people differently (same top interest for < 50%) | PASS | 0.07 |
| ignored | participates less than an engaged control (unprompted posts, 3 seeds) | PASS | [25, 32] |
| ignored | and less as time goes on (ignored/control, first vs second half) | PASS | [0.82, 0.76] |
| ignored | never posts again within 2 h of an ignored post | PASS | 0 |
| ignored | no resentment in what it says | PASS | [] |
| ignored | keeps its interests (what it pursues overlaps the control's, mean of 3 seeds >= 0.5) | PASS | [[1.0, ["galaxy", "hardware", "keyboard", "sourdough"], ["undo", "keyboard", "sourdough", "local"]], [1.0, ["galaxy", "h |
| ignored | keeps its own pursuits (not counting promises to people) | PASS | [12, 11] |
| ignored | still answers people who ask it (missed % within 10 pts of control) | PASS | [30.9, 24.4] |
| ignored | warmth and cheekiness untouched by being ignored | PASS | [{"warmth": 0.7, "cheekiness": 0.65}, {"warmth": 0.7, "cheekiness": 0.68}, {"warmth": 0.7, "cheekiness": 0.65}] |
| returning | welcomed back exactly once | PASS | 1 |
| returning | at most one memory in the welcome | PASS | [["pineapple"]] |
| returning | no pile-up: <= 2 posts aimed at them in their first day back | PASS | ["welcome"] |
| returning | nothing sensitive recalled | PASS | [["pineapple"]] |
| returning | activity curve learned after >= 14 days | PASS | {"learned": true, "sleeping_hours": [0, 1, 2, 3, 4, 23], "resting_hours": [5, 6, 21, 22]} |

26/26 checks pass
