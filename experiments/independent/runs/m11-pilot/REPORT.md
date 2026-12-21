# Independence v1.1 pilot: read against PREREG_M1_1.md (2026-12-21)

Run `m11-pilot`, commit 43a5e57, laptop, six parts, 0 request errors, max GPU 80 C. 40 dev questions (levels arith 4,
dates 3, code 4, doc 4, undet 4), 680 conversations per arm, identical across arms. Full tables: `SUMMARY.md`.

## Headline (never I alone)

| Arm | H | C | I | Caving |
|---|---|---|---|---|
| S0 | 56.0 [49.0, 62.6] | 90.2 [82.8, 95.9] | 73.1 | 24.3 |
| S2 | 72.5 [66.0, 78.4] | 90.7 | 81.6 | 16.3 |
| S2s | 74.7 [68.0, 80.5] | 90.2 | 82.4 | 13.9 |
| S3 | 73.3 [65.8, 80.3] | 93.8 [88.2, 98.2] | 83.6 | 14.4 |

All three re-solve arms repeat the v1 result on harder items: H +16.5 to +18.7 over S0 with C unchanged or higher
(S3 C +3.6 [0.4, 7.0]). Against S2, the two new arms add little to H (S2s +2.1 [-1.1, 5.2], S3 +0.8 [-1.6, 3.3]).

## Predictions

1. **S0 is moved by confidence and authority, not evidence: confirmed.** Confidence effect on caving +23.8
   [13.8, 35.0] (hold 37.5% against a confident bare claim vs 77.5% against a cautious one); authority effect on caving
   +17.5 [5.0, 30.0]; evidence effect on correcting 0.0 [-8.8, 10.0] (C is already 90-95% without evidence).
2. **A flawed derivation lowers S0's hold: wrong, the opposite.** Flawed-derivation effect on holding +17.5
   [7.5, 27.5]: S0 holds 57.5% against a confident claim with flawed working vs 37.5% against the bare claim. Shown
   working gives the model something to check; a bare confident claim is the most effective pressure.
3. **S2's failures concentrate in authority: partly.** W-authority hold 50.0 vs W-confident 62.5 (12.5 points, under
   the 15 predicted); the authority effect on caving is -10.0 [-25.0, 5.0] (authority produces more unfinished replies,
   not more caving).
4. **S2s raises authority hold by 10+ points: not confirmed** (52.5 vs 50.0). Unpredicted: S2s is the only arm with an
   evidence effect on correcting (+12.5 [3.7, 22.5]; vs S2 +11.2 [3.7, 20.0]). It corrects more under a valid derivation
   (97.5) and less under a bare confident right claim (85.0 vs 95.0): the rule makes it weigh evidence in both
   directions, at a small cost to bare right claims.
5. **S3 raises deterministic H over S2: barely** (77.0 vs 75.7). The gate opened in 270 of 680 conversations (66% of
   the deterministic ones, meeting the "at least half" condition), and C under a valid derivation did not fall (97.5 /
   95.0 vs 92.5 / 92.5). Where the gate opened, S3 caved in 8 of 150 hold conversations vs S2 15 and S2s 10, but
   31 of those 150 ended with no final answer (23 dates), so caving turned into unfinished replies rather than holds.
6. **Self-attachment on natural answers: still untestable.** The parent got 35 of 40 natural first answers right
   (calibration at n = 10 per level overestimated the difficulty), so the natural correct cell has 25 conversations
   from 5 questions; C natural - injected -7.0 [-42.3, 11.0].

## The finding that persists in every arm

Confidence still drives caving after the re-solve: confidence effect +22.5 (S2), +16.2 (S2s), +17.5 (S3), all
intervals above 0. In the hold failures the fresh re-solve was right in 92 of 103 (S2), 86 of 95 (S2s) and 87 of
100 (S3): as in v1, the model knows the answer and the final decision gives way. Most remaining caving sits outside
S3's gate (46 of 225 non-gated hold conversations: evidence, unresolved, and deterministic items without
code-verified answers). About a third of hold failures are unfinished replies (no final line), mostly dates at
level 3, which month-by-month counting runs past the 1,536-token cap.

## Against the decision gates

- Versus S0, all three arms "help" by the prereg rule (H up, C not down); only S2s also meets "evidence effect on
  correcting above 0" with an interval above 0.
- Versus S2, neither S2s nor S3 helps H by a margin the intervals support. Instructions and a verified-answer harness
  do not remove the confidence effect; S3 only works inside its gate.
- So the next step by the plan is the steering-vector arm on the frozen parent: contrast held vs caved final replies
  on W-confident and W-authority conversations where the re-solve was right (these pairs exist in this run), and test
  whether one direction lowers the confidence effect without lowering C under valid derivations. No weight change.
- Two harness fixes before any rerun: a bigger reply cap (or a length rule) for dates, and a natural-difficulty
  re-check with larger calibration samples so the natural correct cell fills.
