# PHH Data Lab: first audit (19 Dec 2026)

Source A: GitHub uoftcprg/phh-dataset (commit e01f446), MIT licence, the subset kept on GitHub.

| Set | Hands | Parsed by PokerKit | Fully replayed | Format |
|---|---|---|---|---|
| Pluribus (Brown and Sandholm 2019) | 10,000 | 10,000 | 10,000 | all 6 players, NLHE ("NT"), 100 bb every seat |
| WSOP 2023 Event 43 final table | 83 | 83 | 82 (1 "unable to repair") | 9 variants (mixed game); only 11 hands are NLHE; 2-5 players, 10-130 bb |

Source B: Zenodo record 10796885 (latest version, published 2026-11-28), CC BY 4.0, one archive `data.7z` of 13.92 GB
compressed. It holds what GitHub leaves out: about 36M online NLHE hands from July 2009 (HandHQ, 25NL-1000NL, mixed
seat counts, some stacks unknown = inf), and ACPC heads-up/3-player hands (fixed-limit and heads-up no-limit).
Not downloaded yet.

Reading:
- The Pluribus set is directly usable: same format as our tables (6-max, 100 bb), replays cleanly in PokerKit.
  It is 10K hands, so a reference and test set (strategy statistics, behaviour fingerprints, a sanity
  teacher check), not enough to train on.
- WSOP hands are mostly other variants; only 11 NLHE hands. Not useful beyond format tests.
- The 2009 online set is the behavioural-diversity source (human player pools at many stakes), with the cautions
  in the plan: 2009 play, mixed seat counts and stacks, unknown stacks, rake, duplicates. It needs the
  13.9 GB download + extraction (cloud disk now has ~23 GB free beside the SHARINGAN blueprint), then the same
  audit (variant, seats, stack depth, stakes, duplicates, replay rate) before any import.
- Provenance class for all of it: `historical`, never mixed with synthetic or solver data without allow_mix.
