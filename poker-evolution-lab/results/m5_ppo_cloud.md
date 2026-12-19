# M5 first PPO run (cloud CPU, 6 min) — screening result

Setup: BC init from E1-A decisions (test accuracy 0.918), PPO 115 iterations, 16.6K training hands,
4 CPU PokerKit actors + learner on CPU (learner 9 ms/iter; actors ~280-370 hands/s; PokerKit is the bottleneck).
Training opponents: the five frozen E1 dev opponents + self-play + historical checkpoints.

Final checkpoint only (it115, no picking by in-run evals), paired vs E1-A, adjusted bb/100, 12K hands per lineup:

| Table | Seeds | PPO it115 − E1-A | 95% CI |
|---|---|---|---|
| E1 dev table | 1201 | +190.5 | [127.3, 253.7] |
| E1 dev table | 1202 | +186.9 | [122.6, 251.2] |
| Held-out H1 | 506 | −44.4 | [−104.1, 15.2] |
| Held-out H2 | 506 | −21.1 | [−67.9, 25.6] |
| Held-out H3 | 506 | −59.1 | [−124.8, 6.6] |

BC alone vs E1-A at the dev table: −38.2 [−75.8, −0.6] and −32.3 [−64.8, 0.2].

Reading: PPO learned to exploit the five opponents it trained against (+190 on fresh deals), but did not
generalise: every held-out table is negative (none individually significant). Not progress on the
generalisation leaderboard; no promotion. Same overfitting pattern as E1-A's tuning (dev +183, held-out +24 n.s.).
Next: train against the evolving population and style-switching dev opponents (streams A-E), not fixed fixtures.
