# C1 feature analysis (E1-A decisions, development tables only)

60940 decisions (45721 train / 15219 test, split by whole session). Surrogate MLP imitating E1-A: test accuracy 0.921 (train 0.934; majority-class baseline 0.473). Sensitivity = share of test decisions whose predicted action changes when the feature is shuffled.

Activity vs sensitivity rank correlation: +0.46 overall, +0.40 against the most sensitive stratum.

| Feature | Activity | Sensitivity | Most sensitive stratum | there | flips at 8 / 4 / 2 bits |
|---|---|---|---|---|---|
| preflop_rank | 0.99 | 0.183 | aggressor=none | 0.312 | 0.001 / 0.012 / 0.059 |
| equity_random | 0.99 | 0.182 | spr1-3 | 0.487 | 0.000 / 0.009 / 0.044 |
| facing_bet | 0.30 | 0.161 | street=flop | 0.310 | 0.000 / 0.000 / 0.000 |
| pot_odds | 0.70 | 0.158 | aggressor=style:tight | 0.259 | 0.000 / 0.004 / 0.027 |
| active_share | 0.71 | 0.123 | aggressor=style:aggressive | 0.195 | 0.000 / 0.003 / 0.017 |
| log_to_call_bb | 0.70 | 0.089 | aggressor=station | 0.246 | 0.000 / 0.005 / 0.040 |
| aggr_confidence | 0.54 | 0.067 | aggressor=style:bluffer | 0.143 | 0.000 / 0.001 / 0.005 |
| raises_this_street | 0.43 | 0.062 | aggressor=style:tight | 0.138 | 0.000 / 0.001 / 0.009 |
| raises_preflop | 0.39 | 0.051 | aggressor=style:tight | 0.080 | 0.000 / 0.004 / 0.024 |
| aggr_agg | 0.54 | 0.048 | all-in or large bet | 0.101 | 0.000 / 0.001 / 0.006 |
| log_pot_bb | 0.74 | 0.046 | spr<1 | 0.127 | 0.000 / 0.003 / 0.020 |
| aggr_fold_to_bet | 0.54 | 0.046 | aggressor=style:bluffer | 0.112 | 0.000 / 0.001 / 0.007 |
| hand_category | 0.30 | 0.045 | aggressor=station | 0.156 | 0.000 / 0.002 / 0.026 |
| street_pre | 0.39 | 0.042 | street=flop | 0.081 | 0.000 / 0.000 / 0.000 |
| position | 0.74 | 0.042 | aggressor=style:tight | 0.080 | 0.000 / 0.000 / 0.009 |
| opp_vpip_mean | 0.98 | 0.038 | aggressor=style:tight | 0.118 | 0.000 / 0.001 / 0.012 |
| aggressor_acts_after_me | 0.32 | 0.037 | aggressor=style:aggressive | 0.095 | 0.000 / 0.000 / 0.000 |
| log_spr | 0.74 | 0.031 | spr1-3 | 0.091 | 0.000 / 0.002 / 0.010 |
| opp_fold_to_bet_min | 0.92 | 0.030 | aggressor=style:tight | 0.069 | 0.000 / 0.002 / 0.006 |
| street_flop | 0.17 | 0.028 | street=flop | 0.116 | 0.000 / 0.000 / 0.000 |
| opp_fold_to_bet_mean | 0.99 | 0.028 | aggressor=style:tight | 0.095 | 0.000 / 0.002 / 0.008 |
| opp_pfr_mean | 0.97 | 0.026 | aggressor=style:tight | 0.103 | 0.000 / 0.002 / 0.014 |
| i_was_pre_aggressor | 0.19 | 0.025 | all-in or large bet | 0.058 | 0.000 / 0.000 / 0.000 |
| my_raises_this_hand | 0.28 | 0.024 | aggressor=station | 0.073 | 0.000 / 0.001 / 0.005 |
| opp_agg_mean | 0.99 | 0.021 | aggressor=station | 0.084 | 0.000 / 0.001 / 0.010 |
| street_turn | 0.12 | 0.018 | street=turn | 0.074 | 0.000 / 0.000 / 0.000 |
| board_paired | 0.11 | 0.015 | aggressor=style:tight | 0.046 | 0.000 / 0.000 / 0.000 |
| street_river | 0.09 | 0.011 | spr<1 | 0.066 | 0.000 / 0.000 / 0.000 |
| opp_confidence_mean | 0.93 | 0.011 | aggressor=style:bluffer | 0.025 | 0.000 / 0.002 / 0.005 |
| can_raise | 0.01 | 0.009 | spr<1 | 0.117 | 0.000 / 0.000 / 0.000 |
| straight_draw | 0.05 | 0.008 | aggressor=style:tight | 0.034 | 0.000 / 0.000 / 0.000 |
| log_eff_stack_bb | 0.69 | 0.007 | aggressor=station | 0.039 | 0.000 / 0.002 / 0.002 |
| board_monotone | 0.06 | 0.006 | aggressor=style:aggressive | 0.018 | 0.000 / 0.000 / 0.000 |
| flush_draw | 0.02 | 0.006 | spr1-3 | 0.015 | 0.000 / 0.000 / 0.000 |

All features quantised together, share of decisions that change: 8 bits 0.001, 6 bits 0.005, 4 bits 0.022, 3 bits 0.046, 2 bits 0.121

Storage: exact layer 186 bytes/decision; features 34 x 4 = 136 bytes as float32.

Strata sizes (test): street=preflop 9370, street=flop 2589, street=turn 1881, street=river 1379, spr<1 693, spr1-3 856, spr3-8 1864, spr>8 11806, heads-up 4287, multiway 10932, all-in or large bet 1112, aggressor=aggressive 1599, aggressor=balanced 642, aggressor=none 6751, aggressor=random 1128, aggressor=station 179, aggressor=style:adaptive 929, aggressor=style:aggressive 1147, aggressor=style:bluffer 1007, aggressor=style:positional 1247, aggressor=style:tight 348, aggressor=tight 242

## What it says (exploratory; one surrogate, one recording)

- **Activity is a weak guide to importance.** Rank correlation between activity and sensitivity is +0.46. The opponent averages (VPIP, PFR, aggression, fold-to-bet means) are active in over 90% of decisions but change only 2-4% of them.
- **Rare-but-critical features exist.** `can_raise` is active in 1% of decisions and barely matters overall (0.9%), but changes 11.7% of decisions when the stack-to-pot ratio is below 1. `hand_category` changes 4.5% overall but 10-12% on the river and at low SPR.
- **Sensitivity is situational.** `equity_random` changes 18% of decisions overall but 39-49% on the river, at low SPR and in all-in or large-bet spots.
- **Confidence matters where the stakes are high.** The last aggressor's confidence changes 6.7% of decisions overall and 13.8% facing all-ins or large bets, so confidence estimates should keep their precision.
- **Input precision.** Quantising every feature to 8 bits changes 0.1% of decisions, 4 bits 2.2%, 2 bits 12.1%. These are input-quantisation effects on a surrogate, not network-weight compression; C2 waits for the Stockfish sensitivity results.
- **Lossless layer pays off.** The all-in/large-bet tag was redefined after recording and recomputed from the stored exact states, with no poker re-run.
