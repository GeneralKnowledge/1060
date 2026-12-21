# Pre-registered held-out evaluation v1: results

Pre-registration: `PREREG_v1.md` (sha256 df3b1de9240aeafb), policy `policy_v1.json` (sha256 4821179b7b22b100),
both frozen before the first slice. Run `prereg-v1` on the laptop (GTX 1060, Bonsai-2-9B Q2_0, our engine,
serve.py --agents), 36 slices of ~1 h, 2026-12-19 to 2026-12-21, health checked per slice, accuracy read only
at FINAL. Held-out set = eval minus core = 1,920 items, untouched by any earlier tuning. Item texts and replies
stay private (repo is public); only aggregates are here.

Arms: A `K0.first` (one plain ask, 1x budget), B `K0` (A + cut replies continued at 4x), C `K0-sys.v3`
(Python tool + MBPP+ visible-test repair), D `K0-think` (thinking, 4x), E `K0-policy.v1` (frozen per-task policy:
Zebra 8 samples + Z3-backed clue checker, MBPP+ sample until the visible test passes, think on STEM/IFEval,
tool on HotpotQA, plain elsewhere).

## Accuracy (%)

| task | n | A first | B K0 | E policy | C sys | D think |
|---|---|---|---|---|---|---|
| gsm8k | 350 | 94.3 | 95.7 | 95.7 | 90.9 | 95.4 |
| math500 | 230 | 60.0 | 88.3 | 88.3 | 87.8 | 86.5 |
| mbppplus | 200 | 65.5 | 66.5 | **77.0** | 71.0 | 72.0 |
| mmlupro_stem | 200 | 54.5 | 71.0 | 74.5 | 70.5 | 74.5 |
| mmlupro_know | 200 | 52.0 | 63.0 | 63.0 | 63.0 | **71.0** |
| zebra | 140 | 36.4 | 60.7 | **85.7** | 74.3 | 77.9 |
| ifeval | 250 | 79.2 | 79.6 | 76.0 | **82.0** | 75.6 |
| trivia | 150 | 42.7 | 42.7 | 42.7 | 38.7 | 43.3 |
| hotpot | 200 | 61.0 | 62.5 | 63.5 | 63.5 | 65.5 |
| **macro** | 1920 | 60.6 | 70.0 | **74.0** | 71.3 | 73.5 |

Paired macro deltas (stratified bootstrap, 95% CI). Against A: B +9.4 [+8.0, +10.7], E +13.4 [+11.6, +15.1],
C +10.7 [+8.8, +12.5], D +12.9 [+10.9, +14.9]. Against E: B -4.0 [-5.4, -2.6], C -2.7 [-4.4, -1.2],
D -0.5 [-1.9, +0.9].

## Cost

| | A | B | E | C | D |
|---|---|---|---|---|---|
| tokens | 0.73M | 1.18M | 4.88M* | 1.45M | 5.86M |
| generation time (s) | 6,413 | 7,046 | 25,802 | 15,659 | 81,418 |
| GPU energy (Wh) | 119 | 130 | 407 | 291 | 1,514 |
| macro points per GPU Wh | 0.51 | 0.54 | 0.18 | 0.25 | 0.05 |

\* includes 2.70M tokens of greedy answers reused from the B, C and D arms (identical requests), counted as cost.

Selection (E): Zebra 8 candidates per item, checker-selected answer correct on 120/120 items where a candidate
passed (end-to-end 85.7%); MBPP+ until-pass used 1.28 candidates per item. Tool used only on HotpotQA (12/200).

## Hypotheses

| | pre-registered | result |
|---|---|---|
| H1 | E > B, paired CI above 0; predicted E 72-76, E-B +6 to +9 | **Supported**: E 74.0, E-B +4.0 [+2.6, +5.4]; gain smaller than predicted |
| H2 | E >= D at under half D's tokens | **Not supported as written**: E-D +0.5 [-0.9, +1.9] (a tie), tokens 83% of D. Time 32%, energy 27% of D |
| H3 | E within 2 points of the per-task best of B, C, D | **Supported**: best-of 74.5, E 74.0 |
| H4 | Zebra: E end-to-end > D; checker-selected >= 97% | **Supported**: 85.7 vs 77.9; 100% (120/120) |

## Faults and caveats

- 2 request errors, both MBPP+ (C item in slice 10, E item in slice 17): HTTP 400 after the repair loop's
  conversation outgrew the 8,192-token agent context. Counted wrong, as pre-registered.
- In `workbench/question.py` one candidate's request error ends the whole item, so the remaining candidates of
  the slice-17 item never ran. To fix after this run (treat it as a failed candidate).
- Policy misses visible only now, not tuned on: thinking would have given +8 on MMLU-Pro knowledge, the tool
  arm's IFEval +6. Changing the policy from these numbers would be tuning on the test set.
