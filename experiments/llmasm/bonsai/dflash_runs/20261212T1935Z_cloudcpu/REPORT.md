# DFlash transfer check on Bonsai-9B (PrismML llama.cpp fork, cloud CPU, greedy, acceptance only)

tau = tokens per verify pass = generated / (generated - accepted drafts). Ours for reference, same 4 table prompts (fork MTP draft log 2026-12-07): MTP 2 drafts 2.47, 3 drafts 2.90. Speculative texts can differ from plain at near-ties (CPU batch vs single), so tau is measured on slightly different continuations.

| drafter | n-max | table0 | table1 | table2 | table3 | edit | table0-3 | all | same text as plain |
|---|---|---|---|---|---|---|---|---|---|
| mtp | 2 | 2.06 | 2.59 | 2.78 | 2.27 | 2.69 | 2.39 | 2.45 | 2/5 |
| mtp | 3 | 2.27 | 3.24 | 3.61 | 2.72 | 3.37 | 2.87 | 2.96 | 1/5 |
| dflash2 | 3 | 2.27 | 3.05 | 3.41 | 2.67 | 3.51 | 2.78 | 2.90 | 1/5 |
| dflash2 | 7 | 2.42 | 4.27 | 5.69 | 3.28 | 5.45 | 3.54 | 3.81 | 1/5 |
| dflash2 | 15 | 2.42 | 5.02 | 7.53 | 3.51 | 7.31 | 3.88 | 4.28 | 1/5 |
| zlab | 3 | 1.97 | 3.08 | 3.37 | 2.46 | 3.41 | 2.61 | 2.74 | 1/5 |
| zlab | 7 | 2.06 | 4.34 | 5.22 | 2.75 | 4.92 | 3.15 | 3.40 | 1/5 |
| zlab | 15 | 1.98 | 4.83 | 6.56 | 2.81 | 6.56 | 3.28 | 3.65 | 1/5 |
