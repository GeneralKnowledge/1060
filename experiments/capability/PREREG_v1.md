# Pre-registered held-out evaluation v1 (frozen 2026-12-19, before any held-out item is run)

**Question.** Can Bonsai-2-9B (K0, original Q2_0 weights, our engine) with selective reasoning, tools and independent
verification solve problems it cannot solve reliably when simply asked? And do the separate improvements combine, or
do they only add up their best individual scores on the set they were chosen on?

**Items.** The 1,920 eval items outside the core tier (`--tier heldout`): GSM8K 350, MATH-500 230, MBPP+ 200,
MMLU-Pro STEM 200, MMLU-Pro knowledge 200, ZebraLogic 140, IFEval 250, TriviaQA 150, HotpotQA 200. Ids and hashes are
frozen in `frozen_v1.json`. No run has touched these items. The 1,030 core items and all dev items are development
evidence only.

**Arms.** These are fixed here, with the same items and graders for every arm, all on the laptop with `serve.py --agents`:

| Arm | What | Settings |
|---|---|---|
| A `K0.first` | Bonsai simply asked | greedy, thinking off, original token caps |
| B `K0` | the same with room to finish | A's replies that hit the cap continued at 4x caps (identical to a 4x run under greedy decoding), cap 5,888 |
| C `K0-sys.v3` | Python tool + code repair | tool contract on every task except IFEval, visible-test repair loop (3 rounds) for MBPP+, 4x caps |
| D `K0-think` | thinking | thinking on, 4x thinking caps (cut replies continued on 4 agents x 16K, cap 14,080) |
| E `K0-policy.v1` | the combined policy | `policy_v1.json` through the Workbench path (`experiments/workbench/question.py`) |

**Policy E.** It was chosen on core before this run, by one rule: per task, take the cheapest configuration unless
another beats it by at least 3.0 points on core. Where an independent objective checker exists, add Track 1's
checker layer on top.
- GSM8K, MATH-500, MMLU-Pro knowledge and TriviaQA use B's configuration.
- MMLU-Pro STEM and IFEval use D's (thinking).
- HotpotQA uses C's (tools).
- MBPP+ answers one at a time. Each answer is the repair loop's output; the first is greedy (= C's answer) and the rest are sampled at T 0.7. It stops at the first answer that passes the visible example test, with at most 8 answers.
- ZebraLogic draws 8 answers at T 0.7 and the clue checker picks one.

A greedy answer that a baseline arm already produced with identical settings is reused, not regenerated. Its tokens
still count for E.

**Checkers.** They run in the coding-agent bubblewrap sandbox, and no sandbox means no pass. The hidden graders never
take part in generation, selection or revision.
- ZebraLogic: every clue is parsed into a constraint and the candidate grid is checked against them. Z3 proves this exact
  on 199 of the 200 eval puzzles: every clue parses and the constraints have exactly one solution, which equals the
  published one (`zebra_z3.py`, `zebra_proved_v1.json`). The remaining puzzle has no solution under its parsed
  constraints, so the checker can never pass it.
- MBPP+: the visible example test only. This is heuristic: it cannot show the hidden tests pass.
- Other tasks have no objective checker, so their answers stay "unverified". Majority vote is used only where k > 1.

**Measures, reported per task and macro:**
- Accuracy with a bootstrap 95% CI.
- Paired gains and losses, and a paired macro difference with a stratified bootstrap CI, for every arm against A and against E.
- Tokens, generation time and GPU energy.
- Accuracy per million tokens, per generation hour and per GPU watt-hour.
- Cap hits, unparsed replies, request errors, and the tool-use table.

For E, three measures are kept apart:
- pass@k: some candidate was correct. This is an upper bound.
- Checker-selected accuracy: correct among the answers the checker verified.
- End-to-end accuracy: the deployable score. It counts "none passed" fallbacks and budget stops.

**Hypotheses and predictions, written before the run:**
1. Primary. E beats B on paired macro accuracy, with the 95% CI above 0. Predicted: E about 72 to 76 macro, E − B about +6 to +9.
2. E is at least as accurate as D at under half of D's tokens.
3. Combination. E is compared with the per-task best of B, C and D measured on these same held-out items. If E falls below that ceiling by more than 2 points macro, the gains did not fully combine.
4. ZebraLogic. E's end-to-end accuracy is above D's, and checker-selected accuracy is at least 97%. The Track 1 dev picture (pass@8 = selected = 92.5) is expected to shrink but hold.

**Rules during the run:**
- No policy, threshold, prompt or budget change after the first held-out request.
- A crash is resumed with the same command: finished questions are kept and interrupted ones are redone.
- A code change is allowed only for an infrastructure bug, such as a crash or the sandbox. Each one is logged with its commit, and the affected arm is rerun from the start.
- Request errors and budget stops count as wrong and are reported.
- Every item stays in, including the ZebraLogic puzzle with no solution.
- Known limitation: the engine's batched decoding can split near-ties differently from run to run. That is why the reuse and two-pass equivalences are stated rather than assumed exact.

**Slices.** The run is split into 36 fixed slices of about an hour each (Reuben, 2026-12-19). Slice i holds the
questions at positions j with j % 36 == i in every task (53 to 57 questions), and runs all five arms on them. So every
hour exercises the whole pipeline, and a fault shows up in the first hour, not after a day.

After each slice only health is reported, never accuracy: answered counts, request errors, empty replies, cap hits,
tool errors, repairs, budget stops, none-passed and verified counts, tokens, time and GPU temperature
(`chunk_health.py`). The results are read once, after slice 35, with `FINAL=1`. A slice that fails health is fixed
under the infrastructure-bug rule and rerun. Slices already done are kept unless the fix touches their arms.

**Cost.** This is estimated from core timings at 4x caps: A+B about 3 h, C about 3.5 h, D about 19 h, E about 8 h,
so about 33 GPU hours in all, or 36 slices of roughly 55 to 65 minutes.

Run: `RUN=prereg-v1 CHUNK=<0..35> experiments/capability/run_prereg.sh`, one slice at a time; then `FINAL=1`.
`SMOKE=1` checks the plumbing on 2 dev questions per task first.
