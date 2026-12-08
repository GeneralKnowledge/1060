# C0: on-device coding agent benchmark

Question: can a small low-bit model (Ternary-Bonsai 4B / 9B, Q2_0) work as a Python coding
agent, the kind that would run on an iPhone in ixOS Device Lab: write files, write tests,
run them, fix, and finish?

- `tasks.py`: 8 small build-with-tests tasks in three levels (1 = one function/class,
  2 = a small module with edge cases or sqlite, 3 = several parts, state, two files).
  Each has a hidden acceptance test the agent never sees, and a reference solution.
- `agent_bench.py`: the loop. Each reply is one JSON action
  (`write | read | run | test | done`), forced with llama-server's JSON-schema output.
  Code runs with plain `python3` in a temp folder (10 s per run, 30 s per test run).
  At most 14 steps per task, context 16k, thinking off. The score is the hidden test.
- `c0_run.sh`: runs both Bonsai models on the laptop GPU; refuses if the GPU is busy.

Self-check without a model: `python3 experiments/agent/agent_bench.py --fake --out /tmp/c0-fake`
(writes each reference solution and passes 8/8; hidden tests fail on an empty project).

Outputs per run: `summary.json` (hidden pass rate by model and level, said-done, own tests
passing, invalid actions, steps, tokens, time), `runs.jsonl` (per task, with final files),
`transcripts.jsonl`, `gpu.csv`.

`--tests-first`: two conversations per task. First the model writes one test file from the task
alone (up to 3 tries, must compile). Then a fresh conversation sees the task plus those tests,
marked locked (writes to test files are refused), and writes the code. Same 14-step budget in total.

## Real use case: build a small CLI tool (`real_run.sh`)

The everyday server setup (PrismML fork, Bonsai-2-9B PQ2_0 + MTP, 2 drafts) drives the same loop on
`budget_cli` (`project_tasks.py`): a JSON-backed expense tracker with `add/list/summary/delete`,
argparse, exact money and error handling, up to 30 actions or 15 min. Its 9 hidden tests run the program
as a command. Then `roman`, `lru` and `csv_stats` (5 min each) for comparison with the earlier Q2_0 runs.
`run` now takes arguments (`"budget.py add 5 food"`). `report.py RUN_DIR` prints the paste-back summary.

## Our own code (`run_codebase.sh`)

The agent works on a real file from this repo: `json_constraint.py`, cut at run time from
`experiments/llmasm/bonsai/serve.py` (the JSON-schema checker behind `response_format`), with a small test file for
what already works (`codebase_tasks.py`). Two real gaps, each with hidden tests that fail on the unchanged code:
`json_arrays` (add `minItems` / `maxItems` / `minLength`) and `json_enums` (enum/const with numbers, booleans or null
accept any value today, and a string+null enum crashes). The agent gets an `edit` action (replace one exact,
unique snippet) and reads files with line numbers. It runs first on our no-CUDA engine (`serve.py`, daily
single-chat setup: Q2_0 + 4-bit MTP, tuned profile, 32K), then on the PrismML fork llama-server (PQ2_0-MTP,
2 drafts), up to 8 min per task. `report.py RUN_DIR --diffs` prints what each model changed.

### The 27B on the same tasks (`run_codebase27.sh`)

Bonsai-27B PTQ1_0 on our engine holds only ~5.9K tokens (what is left of the 6 GB after the weights), so it cannot
take the 9B's 12-15K prompts. The run uses the harness's small-context options: `--ctx-budget auto` (every prompt
fits the server's `n_ctx` minus the reply; when it would not, older results are shortened and the oldest steps
dropped, in one go, so later steps only append) and `--read-lines 120` (reads show at most 120 lines, ranges such as
`json_constraint.py:121-240`). The engine keeps its state checkpoints in pinned host RAM (`BONSAI_CK_HOST=1
BONSAI_NCK=3`, checked first by `serve27_check.py --ck`), so each step re-processes only the newest reply and result.
The 9B then runs again with the same budget, so the comparison is the model, not the context.
