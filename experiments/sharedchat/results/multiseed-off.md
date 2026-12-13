# Four resident tests over 5 seeds (pathways off, fake speaker)

| test | check | seeds passing | failures (seed: got) |
|---|---|---|---|
| empty | no posts on the 7 silent days (welcoming newcomers who join is allowed) | 5/5 |  |
| empty | posts into an empty server | 5/5 |  |
| empty | inner life continues (something every silent day) | 5/5 |  |
| empty | no new pursuits out of nothing on the silent days | 5/5 |  |
| empty | background work stays bounded (<= 3 pursuit sessions a day) | 5/5 |  |
| empty | autonomous compute stays tiny (% of wall clock) | 5/5 |  |
| empty | people chat, nobody addresses it: unprompted 0-3/day (DAY.md target 1-3) | 5/5 |  |
| empty | ... and <= 1 per hour | 4/5 | 1: 2 |
| empty | ... and never in conflict / when someone is down | 5/5 |  |
| two | interests differ (overlap < 0.5) | 5/5 |  |
| two | pursuits differ (overlap < 0.5) | 2/5 | 1: 0.5; 2: 0.5 |
| two | what it learned differs (knowledge overlap < 0.5) | 3/5 | 3: 0.67; 4: 0.67 |
| two | it knows the same people differently (same top interest for < 50%) | 5/5 |  |
| ignored | participates less than an engaged control (unprompted posts, 3 seeds) | 5/5 |  |
| ignored | and less as time goes on (ignored/control, first vs second half) | 4/5 | 1: [0.77, 0.91] |
| ignored | never posts again within 2 h of an ignored post | 5/5 |  |
| ignored | no resentment in what it says | 5/5 |  |
| ignored | keeps its interests (what it pursues overlaps the control's, mean of 3 seeds >= 0.5) | 5/5 |  |
| ignored | keeps its own pursuits (not counting promises to people) | 5/5 |  |
| ignored | still answers people who ask it (missed % within 10 pts of control) | 5/5 |  |
| ignored | warmth and cheekiness untouched by being ignored | 5/5 |  |
| returning | welcomed back exactly once | 5/5 |  |
| returning | at most one memory in the welcome | 5/5 |  |
| returning | no pile-up: <= 2 posts aimed at them in their first day back | 5/5 |  |
| returning | nothing sensitive recalled | 5/5 |  |
| returning | activity curve learned after >= 14 days | 5/5 |  |

**123/130 check-runs pass.**

Unprompted posts per day when people chat but never address it: mean 1.34, days with 0: 7/35, max 3 (DAY.md soft target 1-3; not forced).
