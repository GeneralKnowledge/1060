# Four resident tests over 5 seeds (pathways on, fake speaker)

| test | check | seeds passing | failures (seed: got) |
|---|---|---|---|
| empty | no posts on the 7 silent days (welcoming newcomers who join is allowed) | 5/5 |  |
| empty | posts into an empty server | 5/5 |  |
| empty | inner life continues (something every silent day) | 5/5 |  |
| empty | no new pursuits out of nothing on the silent days | 5/5 |  |
| empty | background work stays bounded (<= 3 pursuit sessions a day) | 5/5 |  |
| empty | autonomous compute stays tiny (% of wall clock) | 5/5 |  |
| empty | people chat, nobody addresses it: unprompted 0-3/day (DAY.md target 1-3) | 5/5 |  |
| empty | ... and <= 1 per hour | 5/5 |  |
| empty | ... and never in conflict / when someone is down | 5/5 |  |
| two | interests differ (overlap < 0.5) | 5/5 |  |
| two | pursuits differ (overlap < 0.5) | 2/5 | 0: 0.5; 2: 0.5 |
| two | what it learned differs (knowledge overlap < 0.5) | 4/5 | 2: 0.5 |
| two | it knows the same people differently (same top interest for < 50%) | 5/5 |  |
| ignored | participates less than an engaged control (unprompted posts, 3 seeds) | 5/5 |  |
| ignored | and less as time goes on (ignored/control, first vs second half) | 4/5 | 0: [0.69, 0.79] |
| ignored | never posts again within 2 h of an ignored post | 5/5 |  |
| ignored | no resentment in what it says | 5/5 |  |
| ignored | keeps its interests (what it pursues overlaps the control's, mean of 3 seeds >= 0.5) | 5/5 |  |
| ignored | keeps its own pursuits (not counting promises to people) | 5/5 |  |
| ignored | still answers people who ask it (missed % within 10 pts of control) | 5/5 |  |
| ignored | warmth and cheekiness untouched by being ignored | 5/5 |  |
| returning | welcomed back exactly once | 4/5 | 2: 0 |
| returning | at most one memory in the welcome | 5/5 |  |
| returning | no pile-up: <= 2 posts aimed at them in their first day back | 5/5 |  |
| returning | nothing sensitive recalled | 5/5 |  |
| returning | activity curve learned after >= 14 days | 5/5 |  |

**124/130 check-runs pass.**

Unprompted posts per day when people chat but never address it: mean 1.03, days with 0: 11/35, max 3 (DAY.md soft target 1-3; not forced).

## Pathway coverage report (pathway/0.1, separate acceptance gate)

55 simulated runs. Decision points come from the world's event log (sim.World), never from the resident.

| pathway | world points | records |
|---|---|---|
| agenda | 1461 | 1461 |
| belief | 3420 | 3420 |
| challenge | 945 | 945 |
| reading | 570 | 570 |
| revision | 5 | 5 |
| verification | 3435 | 3435 |

- Coverage problems (missing invocation, wrong pathway, two decisions for one point, record without a point): **0** 
- Replay problems (decision doesn't follow from inputs, wrong dims, id reuse, belief without Self Model change): **0** 
- Posting routes, checked from the platform's side (Discord nonce): 3854 visible posts, 553 of them system messages (audit log, owner-command replies); posts that are neither system nor verified: **0** 
