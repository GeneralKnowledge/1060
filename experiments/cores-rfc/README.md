# Core extraction, Stage 2: contract prototype

Interface stubs, small reference implementations and cross-lab fit tests for the two
shared libraries proposed in the extraction RFC
([doc](https://claude.ai/artifact/U3gz7RbN5ciKPP664wJQ2w)). Nothing here is used by a
lab yet; no lab branch is changed. Intended licence once extracted: MIT.

```bash
cd experiments/cores-rfc && python3 -m pytest -q tests     # numpy + pytest, CPU only, < 1 s
```

## What is decided here

| Contract | Module | Rule it enforces |
|---|---|---|
| Matched blocks | `evolution_core.evaluation.pair` | Blocks match by id; duplicates, missing ids or a stratum mismatch are refused |
| Lab-supplied statistics | `Estimator` protocol, `evidence()` | The core only matches and groups; each lab passes its own estimator (chess: pentanomial Elo, poker: paired per-block CI, Mario: sign test). Generic `NormalMeanCI`, `BootstrapMeanCI`, `SignTest` are optional |
| Promotion | `evolution_core.promotion` | Rules read `Estimate`s only and fail closed if an interval or p-value is missing. `NoConditionWorse` needs explicitly named strata and margins; a missing stratum fails, and so does an unnamed stratum in the evidence |
| Held-out protection | `evolution_core.heldout` | Roles `search`, `dev`, `dev_heldout`, `final`; disjoint seed sets; access only through a `Grant` naming evaluator and purpose (no `allow_heldout` flag); `final` only through a frozen `FinalManifest` (digest-checked, write-once, read-only file), limited uses per candidate; every `dev_heldout`/`final` access appended to an `AccessLog` |
| Provenance | `evolution_core.experiments` | Run manifest (config, seeds by role, git commit + dirty flag, versions); dataset registry refuses changed files |
| Hall of Fame | `evolution_core.hall_of_fame` | Grow-only; roles are the lab's own strings |
| Populations | `evolution_core.populations` | Protocols only (Stage 3); optional, Mario does not use it |
| Resources | `evolution_core.resources` | Protocols only (Stage 3); optional, never imported by the package; accelerators optional inside it |
| Container migration | `compression_core.container` | Three separate guarantees: legacy nnuec files load, legacy PCM1 files load, the new writer is deterministic with a verified checksum. Legacy files must decode to identical contents (names, dtypes, shapes, values, metadata), not re-encode to identical bytes |

## Fit tests

| Test | Lab case |
|---|---|
| `test_fit_chess.py` | A compressed net vs the original over 1,000 game pairs with the lab's pentanomial estimator (`tests/adapters/chess.py`, lab code, not core); final seeds only through a frozen manifest; one confirmation per candidate; tampered manifest detected |
| `test_fit_poker.py` | Duplicate-deal blocks per held-out table; the PR 59 promotion rule (lower bound > 0 and no table worse) as `All(LowerBoundAbove(0), NoConditionWorse(...))`; a regression against one style, a missing table and an unnamed table all refuse promotion; opponent fitting, selection and final confirmation get separate grants |
| `test_fit_mario.py` | Episodes keyed by (state, seed), seen/unseen strata; the core sign test equals `mel/evaluation/compare.py` (b15eac2); training-best and generalist champions; no population or resources module used |
| `test_core_neutral.py` | No game, engine or hardware words in core files; the cores never import each other; importing them loads no optional parts, no torch, no python-chess |
| `test_compression_contract.py` | Old and new toy formats decode to identical contents with different bytes; a single changed value is located; a non-deterministic writer is caught |

## Sources the later stages copy from

| Core part | Source (branch, commit) |
|---|---|
| Funnel, candidate store, dataset registry | chess `experiments/chesslab/pcl/lab.py` (r7kwmj, 8846ec7) |
| NSGA-II | chess `experiments/chesslab/nnuec/evolve.py` (r7kwmj, 8846ec7) |
| Resources | chess `pcl/sysmon.py`, `pcl/bench.py` (8846ec7); Mario `mel/evolution/budget.py` (0426l2, b15eac2) |
| Promotion rule, block CI | poker `tournaments/hall_of_fame.py`, `poker/evaluation/metrics.py`, `tournaments/runner.py` (jiim6c, 2d98d11) |
| Sign test, run manifest | Mario `mel/evaluation/compare.py`, `mel/storage/experiments.py` (b15eac2) |
| Quantisers, packing, mixed precision, QAT | chess `nnuec/quant.py`, `pack.py`, `mixed.py`, `leb128.py`, `qat.py` (8846ec7) |
| PCM1 container, stratified divergence | poker `compression/pcm.py`, `compression/divergence.py` (2d98d11) |

Stockfish-related code (`nnuec/sf18.py`, `nnuec/wasm.py`, `e1b/smallnet.py`, the patch) and
everything importing python-chess stay in the GPL-3.0-or-later chess lab.
