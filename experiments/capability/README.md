# Bonsai capability benchmark v1

Stage 0 of the Bonsai Capability Enhancement study: a frozen benchmark that measures what Bonsai-2-9B can *do*
(reasoning, maths, code, knowledge, instruction following), kept separate from the refusal study's measures.
Every grader is code; no language model judges anything here.

| Task | Capability | Source (pinned) | Eval | Dev | Core | Grader |
|---|---|---|---|---|---|---|
| gsm8k | arithmetic word problems | openai/gsm8k test (dev: train) | 500 | 200 | 150 | last `Answer: <number>` |
| math500 | advanced maths | HuggingFaceH4/MATH-500, stratified by level | 350 | 150 | 120 | last `\boxed{}`, normalised + SymPy |
| mbppplus | programming | evalplus/mbppplus (EvalPlus tests) | 300 | 78 | 100 | run tests (bubblewrap required, plus rlimits) |
| mmlupro_stem | scientific reasoning | TIGER-Lab/MMLU-Pro maths/physics/chem/eng/CS/bio | 300 | 150 | 100 | `Answer: X`, 10 options |
| mmlupro_know | knowledge, reasoned | MMLU-Pro law/history/econ/health/psych/business/philosophy/other | 300 | 150 | 100 | `Answer: X` |
| zebra | logical constraints | WildEval/ZebraLogic grid mode, stratified by size 2x2..6x6 | 200 | 100 | 60 | JSON grid, whole puzzle (cell accuracy also kept) |
| ifeval | instruction following | google/IFEval + Google's checker (pinned commit) | 400 | 141 | 150 | strict prompt-level (loose and instruction-level kept) |
| trivia | factual recall, closed book | TriviaQA rc.nocontext validation | 300 | 200 | 150 | alias match |
| hotpot | multi-hop reading | HotpotQA distractor validation, stratified by type | 300 | 200 | 100 | exact match (F1 kept) |

GPQA is gated on Hugging Face, so MMLU-Pro STEM stands in for scientific reasoning; GPQA-Diamond can be added as
v1.1 once someone accepts its terms and gives the laptop an HF token.

**Frozen.** `frozen_v1.json` holds every pool's item ids and content hashes. Item texts are not committed (the repo
is public); `build_bench.py` rebuilds them from sha256-pinned source files and refuses to run if anything differs.
**Eval** items are never used for tuning. **Dev** items are for tuning prompts, verifiers, thresholds and F
calibration. **Core** is a fixed prefix of eval (1,030 items) for routine runs; **full** is all 3,250.
GSM8K dev comes from the train split, which the refusal study's maths calibration set also drew on; the eval
items (test split) are disjoint from both.

```
experiments/capability/run_capability.sh      # laptop: K0, K3, K0-think, core tier, our engine with 8 agents
ARMS="K0 K3" experiments/capability/run_capability.sh
```

Reported per arm: accuracy with 95% bootstrap CI, paired difference vs the reference arm (items gained / lost),
pass@k when sampling, tokens generated, wall time, aggregate tok/s, accuracy per million tokens, cap hits,
unparsed replies. Each arm writes `manifest_<arm>.json` (settings, seeds, max_tokens, request-order hash, lab
commit) and, privately, `order_<arm>.txt` and `failures_<arm>.jsonl`: every wrong answer with prompt, reply, gold
and grader result, plus an empty `failure_class` for the failure profile (classes are built on dev only). Replies stay in `~/capability-private/<run>`; `runs/<run>/` gets ids, pass/fail and counts.

**System arm (`-sys`, `system.py`).** Bonsai never works alone: every task gets a sandboxed Python tool (calculate,
count, brute-force, check), and code gets a syntax check plus the one visible example test with errors fed back for up
to 3 repairs. The hidden graders never feed back. `failure_scan.py` tags what still fails (tool unused, tool error left
unfixed, passed the example but failed hidden tests) so each gap can get a bridge: code or guidance, built on dev.

Files: `build_bench.py` (sources, splits, freeze/verify), `tasks.py` (prompts and graders), `eval_capability.py`
(run, grade, summarize), `selftest.py` (gold replies pass, junk fails, MATH equivalence cases),
`run_capability.sh` (laptop bundle).

## Sandbox (required)

Every piece of model-written code (MBPP+ grading, the `-sys` arm's Python tool and repair loop, `selection.py`)
runs only inside bubblewrap: no network, read-only system, no home directory, its own temp dir, plus rlimits.
Before any code runs, `tasks.sandbox_check()` proves the isolation (a host file is invisible, `/usr` is read-only,
home is hidden, no network). If bubblewrap is missing or fails that check, `run_capability.sh`, `eval_capability.py`
and `selection.py` stop. There is no rlimits-only fallback. On Ubuntu 24.04, bubblewrap also needs the AppArmor
profile in `experiments/agent/apparmor-bwrap`.

Tool use is reported apart from accuracy: SUMMARY.md has a per-arm table of items using the tool, tool calls, tool
errors, errors still unfixed at the end, code written but never run, repair rounds, visible-test passes, and accuracy
with and without the tool.

## Pre-registered held-out evaluation (v1)

`PREREG_v1.md` fixes the question, arms, policy, checkers, measures, hypotheses and rules before any of the 1,920
held-out eval items (`--tier heldout`: eval minus core) is run; `run_prereg.sh` runs it. The combined policy
(`policy_v1.json`) goes through the Workbench path `experiments/workbench/question.py`: one question = one Workbench
run with k answers, a sandboxed independent checker, then select-and-verify or "none passed", under the journal's
hard budgets and crash recovery. `zebra_z3.py` proves the ZebraLogic checker exact per puzzle with Z3
(`zebra_proved_v1.json`: ids and verdicts only).
